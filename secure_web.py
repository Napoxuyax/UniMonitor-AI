"""Веб-интерфейс UniMonitor AI с авторизацией и проверкой прав."""
import argparse
import os
import getpass
import secrets
import time
from threading import Lock
from http.cookies import SimpleCookie
from http.server import ThreadingHTTPServer
from io import StringIO
from urllib.parse import parse_qs, urlsplit
from html import escape
import pandas as pd
from storage import Store, ROLE_LABELS, EDIT_ROLES
from auth_guard import LoginGuard
from operations import TrainingQueue, diagnostics
from research import candidates
from model_registry import Registry
from core import load_data
from cluster_diagnostics import evaluate_clusters
from anomaly_benchmark import benchmark
from lag_forecast import run as lag_run
from peer_analysis import run as peer_run
from university_profile import profile
from release_diagnostics import panel_quality, rolling_evaluation
from sensitivity import analyze_sensitivity
from temporal_analysis import detect_temporal_anomalies, anomaly_summary, trend_profiles
from reporting import build_report
from web_local import Handler, ROOT, NAV, layout, table

REVIEWER_ROLES = {'reviewer01': 'analyst', 'reviewer02': 'viewer', 'reviewer03': 'viewer'}
LANDING = {'admin': '/admin', 'analyst': '/analyst', 'viewer': '/actual-monitoring'}
GET_ROLES = {
    '/admin': ('admin',),
    '/analyst': EDIT_ROLES,
    '/operations': EDIT_ROLES,
    '/experiments': EDIT_ROLES,
    '/forecast': EDIT_ROLES,
    '/scenario': EDIT_ROLES,
    '/anomalies': EDIT_ROLES,
    '/cluster-quality': EDIT_ROLES,
    '/anomaly-benchmark': EDIT_ROLES,
    '/lag-forecast': EDIT_ROLES,
    '/diagnostics': EDIT_ROLES,
    '/sensitivity': EDIT_ROLES,
    '/eda': EDIT_ROLES,
}
POST_ROLES = {
    '/train': EDIT_ROLES,
    '/import': EDIT_ROLES,
    '/users': ('admin',),
    '/user-role': ('admin',),
}
READ_NAV = {
    '/cluster-quality': 'Качество кластеризации',
    '/temporal': 'Динамика показателей',
    '/anomaly-benchmark': 'Оценка аномалий',
    '/lag-forecast': 'Прогноз по истории',
    '/peers': 'Сопоставимые вузы',
    '/profile': 'Карточка вуза',
    '/diagnostics': 'Диагностика данных',
    '/sensitivity': 'Чувствительность прогнозов',
}
JOB_STATUS = {
    'queued': 'В очереди', 'running': 'Выполняется', 'completed': 'Завершено',
    'failed': 'Ошибка', 'interrupted': 'Прервано',
}


def role_options(selected=None):
    return ''.join(f'<option value="{role}"{" selected" if selected == role else ""}>{name}</option>'
                   for role, name in ROLE_LABELS.items())


class SecureHandler(Handler):
    def session(self):
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get('Cookie',''))
        except Exception:
            return None, None
        token = cookie.get('session')
        if not token:
            return None, None
        with self.server.lock:
            value = self.server.sessions.get(token.value)
            if not value or value['expires'] <= time.monotonic():
                self.server.sessions.pop(token.value, None)
                return None, None
            value = value.copy()
        if self.server.store.role(value['login']) != value['role']:
            with self.server.lock:
                self.server.sessions.pop(token.value, None)
            return None, None
        return token.value, value

    def redirect(self, target, cookie=None):
        self.send_response(303)
        self.send_header('Location', target)
        self.send_header('Cache-Control','no-store')
        if cookie is not None:
            self.send_header('Set-Cookie', cookie)
        self.send_header('Content-Length','0')
        self.end_headers()

    def page(self, title, body, session=None):
        html = layout('/', '<section>'+body+'</section>')
        html = html.replace('<h1>Обзор</h1>', '<h1>'+escape(title)+'</h1>', 1)
        if title == 'Фактический мониторинг вузов':
            notice = 'Фактические данные мониторинга; экспериментальные оценки не являются официальным рейтингом.'
        elif hasattr(self, 'active_source'):
            prefix = 'Тестовые данные: ' if self.active_kind == 'demo' else 'Внешние данные (источник заявлен пользователем): '
            notice = escape(prefix+self.active_source)
        else:
            notice = 'Информационно-аналитическая система мониторинга вузов. Источник данных указан в реестре.'
        html = html.replace('Тестовые данные. Не официальная статистика.', notice, 1)
        return self.send(200, html)

    def login_page(self):
        return self.page('Вход в систему','<form method="post" action="/login"><p>Логин <input name="login" required></p><p>Пароль <input type="password" name="password" required></p><button>Войти</button></form>')

    def form(self, session, action, fields, label):
        return f'<form method="post" action="{action}"><input type="hidden" name="csrf" value="{session["csrf"]}">{fields}<button>{label}</button></form>'

    def check_access(self, route, session, permissions):
        roles = permissions.get(route)
        if roles is not None:
            with self.server.store.connect() as db:
                self.server.store.require(db, session['login'], roles)

    def active_dataset(self, session):
        if session.get('dataset'):
            row = self.server.store.read(session['login'], session['dataset'])
            return load_data(StringIO(row['csv'])), row['name'], row['source'], row['kind']
        return self.server.frame, 'Тестовый набор', 'Тестовый набор', 'demo'

    def dataset_info(self, session):
        frame, name, source, kind = self.active_dataset(session)
        desc = f'{len(frame)} наблюдений; {int(frame.year.min())}–{int(frame.year.max())} гг.'
        label = 'Тестовые данные' if kind == 'demo' else 'Внешние данные'
        return '<p><b>Активный набор:</b> '+escape(name)+'</p><p>'+escape(label+' · '+desc)+'</p><p>Источник: '+escape(source)+'</p>'

    def admin_page(self, session):
        store = self.server.store
        actor = session['login']
        accounts = store.users(actor)
        stats = diagnostics(store, actor)
        body = '<div class="cards">'+''.join(
            f'<div class="metric">{label}<b>{value}</b></div>'
            for label, value in [('Пользователи', len(accounts)), ('Наборы данных', stats['Наборы данных']),
                                 ('Записи журнала', stats['Записи журнала'])])+'</div>'
        body += '<h2>Учётные записи</h2><div class="scroll"><table><thead><tr><th>Логин</th><th>Роль</th><th>Управление</th></tr></thead><tbody>'
        for account in accounts:
            login, role = account['login'], account['role']
            if login == actor:
                controls = 'Текущая учётная запись'
            elif login in self.server.managed_roles:
                controls = 'Роль задана конфигурацией сервера'
            else:
                controls = self.form(session, '/user-role',
                    '<input type="hidden" name="login" value="'+escape(login, quote=True)+'">'
                    '<select name="role" aria-label="Новая роль">'+role_options(role)+'</select>', 'Сохранить')
            body += '<tr><td>'+escape(login)+'</td><td>'+ROLE_LABELS[role]+'</td><td>'+controls+'</td></tr>'
        body += '</tbody></table></div>'
        body += '<h2>Создать пользователя</h2>'+self.form(session, '/users',
            '<p><label>Логин <input name="login" required></label></p>'
            '<p><label>Пароль <input name="password" type="password" minlength="12" autocomplete="new-password" required></label></p>'
            '<label>Роль <select name="role">'+role_options('viewer')+'</select></label>', 'Создать пользователя')
        body += '<h2>Состояние базы данных</h2>'+table(pd.DataFrame([stats]))
        actions = {'bootstrap': 'Создание администратора', 'create_user': 'Создание пользователя',
                   'change_role': 'Изменение роли', 'import': 'Импорт данных', 'train': 'Запуск обучения'}
        audit = [dict(Дата=r['created'], Пользователь=r['login'],
                      Действие=actions.get(r['action'], r['action']), Детали=r['detail'])
                 for r in store.audit(actor)]
        body += '<h2>Журнал действий</h2>'+(table(pd.DataFrame(audit), 500) if audit else '<p>Записей пока нет.</p>')
        return self.page('Администрирование', body, session)

    def analyst_page(self, session):
        body = self.dataset_info(session)
        body += '<div class="workspace-links">'
        for route, title, detail in [
            ('/datasets', 'Наборы данных', 'Импорт CSV и выбор набора для расчётов.'),
            ('/operations', 'Обучение моделей', 'Запуск обучения и контроль состояния задач.'),
            ('/experiments', 'Реестр экспериментов', 'Источники, модели и показатели MAE и RMSE.'),
            ('/actual-monitoring', 'Фактический мониторинг', 'Показатели вузов, поиск и выгрузка.'),
            ('/scenario', 'Сценарный прогноз', 'Расчёт при изменении показателей активного набора.'),
            ('/reports', 'Отчёты', 'Выгрузка аналитического отчёта по активному набору.'),
        ]:
            body += f'<div class="metric"><h2>{title}</h2><p>{detail}</p><a class="btn" href="{route}">Открыть</a></div>'
        body += '</div>'
        return self.page('Рабочее место аналитика', body, session)

    def training_page(self, session):
        body = self.dataset_info(session)
        body += '<p>Для обучения прогноза трудоустройства необходимы не менее четырёх целевых лет с последовательными наблюдениями.</p>'
        options = ''.join('<option>'+escape(name)+'</option>' for name, _ in candidates())
        body += self.form(session, '/train', '<label>Модель <select name="model">'+options+'</select></label>', 'Запустить обучение')
        jobs = self.server.training.list(session['login'])
        rows = [dict(Создано=j['created'], Пользователь=j['actor'], Модель=j['model'],
                     Статус=JOB_STATUS.get(j['status'], j['status']),
                     Эксперимент=j.get('experiment', '—'), Сообщение=j.get('error', '—'))
                for j in jobs]
        body += '<h2>'+('Все задачи обучения' if session['role'] == 'admin' else 'Мои задачи обучения')+'</h2>'
        body += '<p><a class="btn" href="/operations">Обновить статус</a> <a class="btn" href="/experiments">Реестр экспериментов</a></p>'
        body += table(pd.DataFrame(rows)) if rows else '<p>Задач пока нет.</p>'
        return self.page('Задачи обучения', body, session)

    def do_GET(self):
        route = urlsplit(self.path).path
        token, session = self.session()
        if route == '/login':
            return self.login_page()
        if not session:
            return self.redirect('/login')
        store = self.server.store
        actor = session['login']
        try:
            self.check_access(route, session, GET_ROLES)
            if route in ('/actual-monitoring','/actual-download'):
                from actual_monitoring import load_panel
                from actual_dashboard import dashboard, select_rows
                frame = load_panel()
                query = parse_qs(urlsplit(self.path).query)
                if route == '/actual-download':
                    rows = select_rows(frame, int(query.get('year',['2025'])[0]), query.get('region',[''])[0], query.get('search',[''])[0][:200])
                    # Guard spreadsheet formula interpretation in text columns.
                    for col in ('name','region'):
                        rows[col] = rows[col].map(lambda v: "'"+v if isinstance(v,str) and v.startswith(('=','+','-','@','\t','\r')) else v)
                    return self.send(200,rows.to_csv(index=False).encode('utf-8-sig'),'text/csv; charset=utf-8','actual-monitoring.csv')
                return self.page('Фактический мониторинг вузов',dashboard(frame,query),session)
            if route == '/analyst':
                return self.analyst_page(session)
            if route == '/operations':
                return self.training_page(session)
            if route == '/experiments':
                records = self.server.registry.list()
                rows = [dict(Модель=r['model'], Источник=r['source'], Год=r['test_year'],
                             MAE=r['metrics']['MAE'], RMSE=r['metrics']['RMSE'],
                             ID=r['id'], Дата=r['created_utc']) for r in records]
                body = '<p><a class="btn" href="/operations">Перейти к обучению</a></p>'
                body += table(pd.DataFrame(rows)) if rows else '<p>Экспериментов пока нет. Запустите обучение в разделе задач.</p>'
                return self.page('Реестр экспериментов', body, session)
            if route == '/datasets':
                rows = store.list(actor)
                body = self.dataset_info(session)
                if rows:
                    display = [dict(ID=r['id'], Название=r['name'], Источник=r['source'],
                                    Тип='Тестовые данные' if r['kind']=='demo' else 'Внешние данные',
                                    Дата=r['created']) for r in rows]
                    body += table(pd.DataFrame(display))
                active = session.get('dataset') or 0
                choices = ''.join(f'<option value="{key}"{" selected" if key == active else ""}>{escape(name)}</option>'
                                  for key, name in [(0, 'Тестовый набор')]+[(r['id'],r['name']) for r in rows])
                body += self.form(session, '/select', '<label>Набор <select name="dataset">'+choices+'</select></label>', 'Выбрать')
                if session['role'] in EDIT_ROLES:
                    body += '<h2>Импорт набора данных</h2>'
                    body += '<p>Вставьте CSV со столбцами university, region, year, students, score, research, income, employment.</p>'
                    body += self.form(session,'/import','<p><label>Название <input name="name" required></label></p><p><label>Источник <input name="source" required></label></p><label>CSV (заголовок и строки)<textarea name="csv" rows="12" cols="65" required></textarea></label><p><label>Тип <select name="kind"><option value="external">Внешние данные</option><option value="demo">Тестовые данные</option></select></label></p>','Импортировать')
                else:
                    body += '<p>Доступны просмотр и выбор зарегистрированных наборов. Добавление данных выполняет аналитик или администратор.</p>'
                return self.page('Реестр наборов данных',body,session)
            if route == '/admin':
                return self.admin_page(session)
            self.active_frame, _, self.active_source, self.active_kind = self.active_dataset(session)
            if route == '/sensitivity':
                query = parse_qs(urlsplit(self.path).query)
                step = float(query.get('step',['10'])[0])
                year = int(query.get('year',[self.active_frame.year.max()])[0])
                details, summary, ranges, manifest = analyze_sensitivity(self.active_frame, year, step)
                body = '<p>Изменение одного фактора при неизменных остальных. Результат не является причинной оценкой.</p>'
                body += f'<form action="/sensitivity"><label>Год <input type="number" name="year" value="{year}"></label><label>Шаг, % <input type="number" name="step" min="1" max="50" value="{step}"></label><button>Рассчитать</button></form>'
                body += '<h2>Чувствительность прогнозов</h2>'+table(summary)
                body += '<h2>Диапазоны обучающих данных</h2>'+table(ranges)
                body += '<h2>Детализация (первые 100 записей)</h2>'+table(details.head(100))
                return self.page('Анализ чувствительности',body,session)
            if route == '/diagnostics':
                coverage, gaps = panel_quality(self.active_frame)
                body = '<p>Охват относительно всех организаций активного набора, а не генеральной совокупности.</p>'+table(coverage)+table(gaps.head(100))
                if parse_qs(urlsplit(self.path).query).get('run') == ['1']:
                    folds, summary, _ = rolling_evaluation(self.active_frame)
                    body += '<h2>Устойчивость прогнозов</h2>'+table(summary)+table(folds)
                else:
                    body += '<a href="/diagnostics?run=1">Оценить прогнозы по годам</a>'
                return self.page('Качество панели данных',body,session)
            if route == '/profile':
                query = parse_qs(urlsplit(self.path).query)
                year = int(query.get('year',[self.active_frame.year.max()])[0])
                names = sorted(self.active_frame.loc[self.active_frame.year.eq(year),'university'].unique())
                if not names:
                    raise ValueError('Нет данных за указанный год')
                name = query.get('university',[names[0]])[0]
                k = int(query.get('k',['10'])[0])
                wants_forecast = query.get('forecast') == ['1']
                if wants_forecast and session['role'] not in EDIT_ROLES:
                    return self.send(403, 'Недостаточно прав для расчёта прогноза')
                result = profile(self.active_frame,name,year,k,self.active_source,self.active_kind,wants_forecast)
                years = ''.join(f'<option {"selected" if y==year else ""}>{int(y)}</option>' for y in sorted(self.active_frame.year.unique()))
                options = ''.join(f'<option {"selected" if n==name else ""}>{escape(n)}</option>' for n in names)
                body = '<p>Источник: '+escape(self.active_source)+'; тип: '+('тестовые данные' if self.active_kind=='demo' else 'внешние данные')+'</p>'
                body += '<form action="/profile"><select name="year">'+years+'</select><button>Выбрать год</button></form>'
                forecast_field = '<label><input type="checkbox" name="forecast" value="1"> Рассчитать прогноз</label>' if session['role'] in EDIT_ROLES else ''
                body += f'<form action="/profile"><input type="hidden" name="year" value="{year}"><select name="university">{options}</select><input type="number" name="k" min="3" max="50" value="{k}">{forecast_field}<button>Показать карточку</button></form>'
                body += '<h2>'+escape(name)+'</h2>'+table(pd.DataFrame(list(result['manifest']['status'].items()),columns=['Блок','Статус']))
                labels = {'indicators':'Показатели','history':'История','trends':'Тренды','anomalies':'Диагностика изменений','rank':'Рейтинг','rank_sensitivity':'Устойчивость рейтинга','peers':'Сравнение с вузами','recommendations':'Рекомендации','forecast':'Прогноз','forecast_metrics':'Контрольные метрики'}
                for key,label in labels.items():
                    body += '<h2>'+label+'</h2>'+(table(result[key]) if not result[key].empty else '<p>Нет результатов</p>')
                return self.page('Карточка вуза',body,session)
            if route == '/peers':
                query = parse_qs(urlsplit(self.path).query)
                year = int(query.get('year',[self.active_frame.year.max()])[0])
                k = int(query.get('k',['10'])[0])
                result = peer_run(self.active_frame,year,k)
                choices = ''.join(f'<option {"selected" if y==year else ""}>{int(y)}</option>' for y in sorted(self.active_frame.year.unique()))
                body = '<p>Сравнение по численности студентов, без учёта профиля. Результаты не доказывают причины отставания.</p>'
                body += f'<form action="/peers"><select name="year">{choices}</select><input type="number" name="k" min="3" max="50" value="{k}"><button>Сравнить</button></form>'
                body += '<h2>Сводка</h2>'+table(result['summary'])+'<h2>Рекомендации</h2>'+table(result['recommendations'])
                return self.page('Сопоставимые вузы',body,session)
            if route == '/lag-forecast':
                body = '<p>Прогноз по истории за три последовательных года. Последний целевой год исключён из выбора модели.</p><a class="btn" href="/lag-forecast?run=1">Выполнить эксперимент</a>'
                if parse_qs(urlsplit(self.path).query).get('run') == ['1']:
                    results = lag_run(self.active_frame)
                    body += '<h2>Контрольные метрики</h2>'+table(results['comparison'])+'<h2>Прогноз</h2>'+table(results['forecast'])
                return self.page('Прогноз по истории',body,session)
            if route == '/anomaly-benchmark':
                metrics, _, manifest = benchmark(self.active_frame)
                body = '<p>Проверка на искусственно внесённых отклонениях. Исходные записи не являются подтверждённо нормальными.</p>'
                return self.page('Оценка обнаружения аномалий',body+table(metrics)+table(pd.DataFrame([manifest])),session)
            if route == '/temporal':
                anomalies = detect_temporal_anomalies(self.active_frame)
                flagged = anomalies[anomalies.anomaly.eq(True)].sort_values('robust_score', key=abs, ascending=False)
                body = '<p>Скачки оцениваются относительно предыдущих годовых изменений. Флаги не доказывают ошибку данных.</p>'
                body += '<h2>Сводка диагностики</h2>'+table(anomaly_summary(anomalies))
                body += '<h2>Аномальные изменения</h2>'+table(flagged.head(100))
                body += '<h2>Тренды (первые 100 записей)</h2>'+table(trend_profiles(self.active_frame).head(100))
                return self.page('Динамика показателей',body,session)
            if route == '/cluster-quality':
                metrics, _, profiles = evaluate_clusters(self.active_frame)
                return self.page('Качество кластеризации', table(metrics)+table(profiles), session)
            if route == '/download':
                _, bundle, _ = build_report(self.active_frame,self.active_source,self.active_kind)
                return self.send(200,bundle,'application/zip','report.zip')
            return super().do_GET()
        except (ValueError,PermissionError) as exc:
            return self.send(400 if isinstance(exc,ValueError) else 403,escape(str(exc)))

    def send(self,status,body,mime='text/html; charset=utf-8',filename=None):
        if isinstance(body,str) and '<aside>' in body:
            _, session = self.session()
            if session:
                path = urlsplit(self.path).path
                role = session['role']
                def links(items):
                    return ''.join(f'<a href="{route}"{" class=active" if path == route else ""}>{escape(title)}</a>'
                                   for route, title in items if role in GET_ROLES.get(route, ROLE_LABELS))
                nav = '<div class="account"><strong>'+escape(session['login'])+'</strong><span>'+ROLE_LABELS[role]+'</span>'+self.form(session,'/logout','','Выйти')+'</div><nav>'
                if role == 'admin':
                    nav += '<p>Администрирование</p>'+links([('/admin','Административная панель')])
                if role in EDIT_ROLES:
                    nav += '<p>Работа аналитика</p>'+links([
                        ('/analyst','Рабочее место аналитика'), ('/datasets','Наборы данных'),
                        ('/operations','Задачи обучения'), ('/experiments','Реестр экспериментов')])
                else:
                    nav += links([('/datasets', 'Просмотр наборов данных')])
                nav += '<p>Мониторинг и экспорт</p>'+links([('/actual-monitoring','Фактический мониторинг'), ('/reports','Отчёты')])
                nav += '<p>Анализ активного набора</p>'+links([(route,title) for route,title in NAV.items() if route != '/reports'])
                nav += '<p>Дополнительные расчёты</p>'+links(READ_NAV.items())
                nav += '</nav>'
                start = body.index('<nav>')
                end = body.index('</nav>', start)+len('</nav>')
                body = body[:start]+nav+body[end:]
                if hasattr(self,'active_source'):
                    body = body.replace('Тестовые данные. Не официальная статистика.',escape(('Тестовые данные: ' if self.active_kind=='demo' else 'Внешние данные (источник заявлен пользователем): ')+self.active_source))
            else:
                if urlsplit(self.path).path != '/login':
                    return self.redirect('/login')
                body = body.replace('<nav>','<nav hidden>')
        return super().send(status,body,mime,filename)

    def do_POST(self):
        route = urlsplit(self.path).path
        try:
            length = int(self.headers.get('Content-Length','0'))
            if not 0 < length <= 30_000_000:
                return self.send(413,'Недопустимый размер запроса')
            if self.headers.get_content_type() != 'application/x-www-form-urlencoded':
                return self.send(415,'Неподдерживаемый формат')
            form = parse_qs(self.rfile.read(length).decode('utf-8'),max_num_fields=12)
            def field(name):
                return form.get(name,[''])[0]
            store = self.server.store
            token, session = self.session()
            if route == '/login':
                address = self.client_address[0]
                if not self.server.login_guard.reserve(address):
                    return self.send(429,'Слишком много попыток входа. Повторите через минуту.')
                login = field('login')
                role = store.authenticate(login,field('password'))
                if not role:
                    return self.send(401,'Неверный логин или пароль')
                self.server.login_guard.clear(address)
                old_token = token
                token = secrets.token_urlsafe(32)
                with self.server.lock:
                    if old_token:
                        self.server.sessions.pop(old_token, None)
                    now = time.monotonic()
                    self.server.sessions = {k:v for k,v in self.server.sessions.items() if v['expires']>now}
                    self.server.sessions[token] = dict(login=login,role=role,csrf=secrets.token_urlsafe(32),expires=now+3600,dataset=0)
                return self.redirect(LANDING[role],f'session={token}; HttpOnly; SameSite=Strict; Path=/; Max-Age=3600')
            if not session or not secrets.compare_digest(field('csrf'),session['csrf']):
                return self.send(403,'Недействительная сессия или CSRF-токен')
            actor = session['login']
            self.check_access(route, session, POST_ROLES)
            if route == '/logout':
                with self.server.lock:
                    self.server.sessions.pop(token,None)
                return self.redirect('/login','session=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict')
            if route == '/train':
                if field('model') not in dict(candidates()):
                    raise ValueError('Неизвестная модель')
                frame, _, source, kind = self.active_dataset(session)
                self.server.training.submit(actor,frame,source,kind,field('model'))
                return self.redirect('/operations')
            if route == '/select':
                dataset = int(field('dataset'))
                if dataset:
                    store.read(actor,dataset)
                with self.server.lock:
                    if token not in self.server.sessions:
                        return self.send(403,'Сессия завершена')
                    self.server.sessions[token]['dataset']=dataset
                return self.redirect('/datasets')
            if route == '/import':
                store.save(actor,field('name'),field('source'),field('kind'),field('csv'))
                return self.redirect('/datasets')
            if route == '/users':
                login, role = field('login'), field('role')
                if login in self.server.managed_roles and self.server.managed_roles[login] != role:
                    raise PermissionError('Роль задана конфигурацией сервера')
                store.create_user(actor,login,field('password'),role)
                return self.redirect('/admin')
            if route == '/user-role':
                login = field('login')
                if login in self.server.managed_roles:
                    raise PermissionError('Роль задана конфигурацией сервера')
                if store.change_role(actor, login, field('role')):
                    with self.server.lock:
                        self.server.sessions = {k:v for k,v in self.server.sessions.items() if v['login'] != login}
                return self.redirect('/admin')
            return self.send(404,'Страница не найдена')
        except PermissionError:
            return self.send(403,'Недостаточно прав')
        except (ValueError,UnicodeError):
            return self.send(400,'Некорректные данные запроса')
        except __import__('sqlite3').IntegrityError:
            return self.send(409,'Конфликт данных')

def provision_users(store):
    admin_password = os.environ.get('UNIMONITOR_ADMIN_PASSWORD')
    if not admin_password:
        return {}
    admin = os.environ.get('UNIMONITOR_ADMIN_LOGIN', 'admin')
    accounts = {
        login: (os.environ.get(f'UNIMONITOR_REVIEWER_{index}_PASSWORD'), role)
        for index, (login, role) in enumerate(REVIEWER_ROLES.items(), 1)
    }
    store.provision_accounts(admin, admin_password, accounts)
    return {admin: 'admin', **REVIEWER_ROLES}


def create_secure_server(port, database, registry=None, host="127.0.0.1"):
    store = Store(database)
    managed_roles = provision_users(store)
    frame = load_data(ROOT/'data/demo.csv')
    model_registry = Registry(registry or ROOT / "model_runs")
    server = ThreadingHTTPServer((host,port),SecureHandler)
    server.store = store
    server.managed_roles = managed_roles
    server.registry = model_registry
    server.training = TrainingQueue(server.registry, store=store)
    server.frame = frame
    server.sessions = {}
    server.login_guard = LoginGuard()
    server.lock = Lock()
    return server

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=8080)
    parser.add_argument('--database',default='unimonitor.db')
    parser.add_argument('--init-admin',action='store_true')
    parser.add_argument('--host',default='127.0.0.1')
    parser.add_argument('--registry',default=str(ROOT / 'model_runs'))
    args = parser.parse_args()
    if args.init_admin:
        print('Создан:',Store(args.database).bootstrap(input('Логин: '),getpass.getpass('Пароль (12+ символов): ')))
    else:
        server = create_secure_server(args.port,args.database,args.registry,args.host)
        print(f'http://127.0.0.1:{args.port}',flush=True)
        server.serve_forever()
