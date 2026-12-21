from http.cookiejar import CookieJar
from threading import Thread
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import build_opener, HTTPCookieProcessor
import re
import time

import pytest

from secure_web import create_secure_server, provision_users
from storage import Store

PASSWORDS = {
    'admin': 'test-admin-password',
    'reviewer01': 'test-reviewer-one',
    'reviewer02': 'test-reviewer-two',
    'reviewer03': 'test-reviewer-three',
}
ROLES = {'admin': 'admin', 'reviewer01': 'analyst', 'reviewer02': 'viewer', 'reviewer03': 'viewer'}


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setenv('UNIMONITOR_ADMIN_LOGIN', 'admin')
    monkeypatch.setenv('UNIMONITOR_ADMIN_PASSWORD', PASSWORDS['admin'])
    for index in range(1, 4):
        monkeypatch.setenv(f'UNIMONITOR_REVIEWER_{index}_PASSWORD', PASSWORDS[f'reviewer0{index}'])


def credentials(store):
    with store.connect() as db:
        return {r['login']: (r['salt'], r['digest']) for r in db.execute('SELECT login,salt,digest FROM users')}


def old_database(path):
    store = Store(path)
    store.bootstrap('admin', PASSWORDS['admin'])
    for login in list(ROLES)[1:]:
        store.create_user('admin', login, PASSWORDS[login], 'viewer')
    return store


def test_fresh_provisioning(tmp_path, configured):
    store = Store(tmp_path/'new.sqlite')
    assert provision_users(store) == ROLES
    assert {login: store.authenticate(login, pwd) for login, pwd in PASSWORDS.items()} == ROLES


def test_existing_accounts_and_data_preserved(tmp_path, configured):
    store = old_database(tmp_path/'old.sqlite')
    store.create_user('admin', 'other', 'unchanged-password', 'analyst')
    before = credentials(store)
    csv = 'university,region,year,students,score,research,income,employment\nA,X,2025,100,60,5,10,70\n'
    key = store.save('admin', 'Existing dataset', 'Existing source', 'external', csv)
    provision_users(store)
    assert credentials(store) == before
    assert store.read('admin', key)['name'] == 'Existing dataset'
    assert store.authenticate('other', 'unchanged-password') == 'analyst'
    assert {login: store.authenticate(login, pwd) for login, pwd in PASSWORDS.items()} == ROLES
    after = store.audit('admin')
    assert after[0]['action'] == 'change_role'
    assert 'reviewer01: viewer -> analyst' == after[0]['detail']
    provision_users(Store(store.path))
    assert Store(store.path).audit('admin') == after


def test_existing_role_migrates_without_resetting_password(tmp_path, configured, monkeypatch):
    store = old_database(tmp_path/'old.sqlite')
    before = credentials(store)
    monkeypatch.delenv('UNIMONITOR_REVIEWER_1_PASSWORD')
    provision_users(store)
    assert store.authenticate('reviewer01', PASSWORDS['reviewer01']) == 'analyst'
    assert credentials(store) == before


def test_mismatched_password_rolls_back(tmp_path, configured, monkeypatch):
    store = old_database(tmp_path/'old.sqlite')
    before = credentials(store)
    audit = store.audit('admin')
    monkeypatch.setenv('UNIMONITOR_REVIEWER_2_PASSWORD', 'different-password')
    with pytest.raises(RuntimeError, match='reviewer02'):
        provision_users(store)
    assert store.authenticate('reviewer01', PASSWORDS['reviewer01']) == 'viewer'
    assert credentials(store) == before
    assert store.audit('admin') == audit


def test_wrong_admin_does_not_change_existing_roles(tmp_path, configured, monkeypatch):
    store = old_database(tmp_path/'old.sqlite')
    monkeypatch.setenv('UNIMONITOR_ADMIN_PASSWORD', 'incorrect-admin-password')
    with pytest.raises(RuntimeError, match='Administrator'):
        provision_users(store)
    assert store.role('reviewer01') == 'viewer'


@pytest.fixture(scope='module')
def deployed(tmp_path_factory):
    root = tmp_path_factory.mktemp('roles')
    path = root/'existing.sqlite'
    old = old_database(path)
    before = credentials(old)
    expected_env = {'UNIMONITOR_ADMIN_LOGIN': 'admin',
                    'UNIMONITOR_ADMIN_PASSWORD': PASSWORDS['admin']}
    expected_env.update({f'UNIMONITOR_REVIEWER_{i}_PASSWORD': PASSWORDS[f'reviewer0{i}'] for i in range(1, 4)})
    with pytest.MonkeyPatch.context() as patch:
        for key, value in expected_env.items():
            patch.setenv(key, value)
        server = create_secure_server(0, path, root/'models', '0.0.0.0')
    assert credentials(server.store) == before
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f'http://127.0.0.1:{server.server_port}'
    server.shutdown()
    server.server_close()
    server.training.close()
    thread.join()


def login(base, user, password=None):
    client = build_opener(HTTPCookieProcessor(CookieJar()))
    response = client.open(base+'/login', urlencode({'login': user, 'password': password or PASSWORDS[user]}).encode())
    landing, page = response.geturl(), response.read().decode()
    return client, landing, page


def get(client, base, route):
    return client.open(base+route, timeout=20).read().decode()


def csrf(client, base):
    return re.search(r'name="csrf" value="([^"]+)"', get(client, base, '/datasets'))[1]


def post(client, base, route, **data):
    return client.open(base+route, urlencode(data).encode(), timeout=20).read().decode()


def denied(call):
    with pytest.raises(HTTPError) as exc:
        call()
    assert exc.value.code == 403


@pytest.mark.parametrize('user,route,role', [
    ('admin', '/admin', 'Администратор'),
    ('reviewer01', '/analyst', 'Аналитик'),
    ('reviewer02', '/actual-monitoring', 'Наблюдатель'),
    ('reviewer03', '/actual-monitoring', 'Наблюдатель'),
])
def test_landing_and_menu(deployed, user, route, role):
    server, base = deployed
    client, landing, page = login(base, user)
    assert landing == base+route
    assert f'<strong>{user}</strong><span>{role}</span>' in page
    assert ('href="/admin"' in page) == (user == 'admin')
    assert ('href="/analyst"' in page) == (user in ('admin', 'reviewer01'))
    assert ('href="/operations"' in page) == (user in ('admin', 'reviewer01'))
    assert ('href="/experiments"' in page) == (user in ('admin', 'reviewer01'))
    assert ('href="/scenario"' in page) == (user in ('admin', 'reviewer01'))
    assert 'href="/actual-monitoring"' in page
    if user == 'admin':
        assert all(name in page for name in PASSWORDS)
        assert 'Журнал действий' in page
        assert all(secret not in page for pair in credentials(server.store).values() for secret in pair)
    dataset_page = get(client, base, '/datasets')
    assert ('action="/import"' in dataset_page) == (user in ('admin', 'reviewer01'))


@pytest.mark.parametrize('user', ['reviewer02', 'reviewer03'])
def test_observers_cannot_bypass_menu(deployed, user):
    server, base = deployed
    client, _, _ = login(base, user)
    for route in ('/admin', '/analyst', '/operations', '/experiments', '/forecast?run=1',
                  '/scenario', '/anomalies', '/cluster-quality', '/anomaly-benchmark',
                  '/lag-forecast?run=1', '/diagnostics?run=1', '/sensitivity', '/eda',
                  '/profile?forecast=1'):
        denied(lambda: get(client, base, route))
    token = csrf(client, base)
    denied(lambda: post(client, base, '/users', csrf=token, login='unauthorized', password='very-long-password', role='admin'))
    denied(lambda: post(client, base, '/user-role', csrf=token, login=user, role='admin'))
    denied(lambda: post(client, base, '/train', csrf=token, model='Ridge alpha=1.0'))
    denied(lambda: post(client, base, '/import', csrf=token, name='x', source='x', kind='external', csv=server.frame.to_csv(index=False)))
    assert 'Реестр наборов данных' in post(client, base, '/select', csrf=token, dataset=0)
    assert 'Сравнение показателей' in get(client, base, '/actual-monitoring')
    with client.open(base+'/actual-download?year=2025') as response:
        assert response.headers.get_content_type() == 'text/csv'
    with client.open(base+'/download') as response:
        assert response.headers.get_content_type() == 'application/zip'


def test_analyst_can_import_and_train_but_not_administer(deployed):
    server, base = deployed
    analyst, _, _ = login(base, 'reviewer01')
    admin, _, _ = login(base, 'admin')
    denied(lambda: get(analyst, base, '/admin'))
    token = csrf(analyst, base)
    denied(lambda: post(analyst, base, '/users', csrf=token, login='unauthorized', password='very-long-password', role='admin'))
    denied(lambda: post(analyst, base, '/user-role', csrf=token, login='reviewer02', role='analyst'))
    denied(lambda: post(analyst, base, '/train', model='Ridge alpha=1.0'))
    post(analyst, base, '/import', csrf=token, name='Analyst dataset', source='Test input', kind='demo', csv=server.frame.to_csv(index=False))
    dataset = server.store.list('reviewer01')[0]['id']
    post(analyst, base, '/select', csrf=token, dataset=dataset)
    assert 'Analyst dataset' in get(analyst, base, '/analyst')
    assert 'Analyst dataset' not in get(admin, base, '/operations')
    post(analyst, base, '/train', csrf=token, model='Ridge alpha=1.0')
    until = time.monotonic()+20
    while time.monotonic() < until:
        jobs = server.training.list('reviewer01')
        if jobs and jobs[0]['status'] not in ('queued', 'running'):
            break
        time.sleep(.05)
    assert jobs[0]['status'] == 'completed', jobs
    assert 'Завершено' in get(analyst, base, '/operations')
    assert 'Ridge alpha=1.0' in get(analyst, base, '/experiments')
    assert 'reviewer01' in get(admin, base, '/operations')
    assert any(r['login']=='reviewer01' and r['action']=='train' for r in server.store.audit('admin'))


def test_admin_creates_and_changes_role_and_invalidates_session(deployed):
    server, base = deployed
    admin, _, _ = login(base, 'admin')
    token = csrf(admin, base)
    password = 'extra-user-password'
    post(admin, base, '/users', csrf=token, login='extra', password=password, role='viewer')
    user, _, _ = login(base, 'extra', password)
    before = credentials(server.store)['extra']
    denied(lambda: post(admin, base, '/user-role', csrf=token, login='reviewer02', role='admin'))
    post(admin, base, '/user-role', csrf=token, login='extra', role='analyst')
    assert credentials(server.store)['extra'] == before
    assert user.open(base+'/analyst').geturl() == base+'/login'
    user, landing, page = login(base, 'extra', password)
    assert landing == base+'/analyst'
    assert '<strong>extra</strong><span>Аналитик</span>' in page
    denied(lambda: get(user, base, '/admin'))


def test_training_queue_checks_actor(deployed):
    server, _ = deployed
    with pytest.raises(PermissionError):
        server.training.submit('reviewer02', server.frame, 'Test input', 'demo', 'Ridge alpha=1.0')
    with pytest.raises(PermissionError):
        server.training.list('reviewer03')
