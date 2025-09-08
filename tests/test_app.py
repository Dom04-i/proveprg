import pytest
from app import app

@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client

def test_index(client):
    response = client.get('/')
    assert response.status_code == 200
    assert b"Sexy Shop" in response.data

def test_products(client):
    response = client.get('/products')
    assert response.status_code == 200
    assert b"Prodotto A" in response.data
