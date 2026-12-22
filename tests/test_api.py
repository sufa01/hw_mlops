import numpy as np

from app.model import MODEL_NAME


def test_server_metadata(client):
    response = client.get("/v2")
    assert response.status_code == 200
    assert response.json()["name"] == "mobilenetv3-inference"


def test_live(client):
    assert client.get("/v2/health/live").status_code == 200


def test_model_metadata(client):
    response = client.get(f"/v2/models/{MODEL_NAME}")
    assert response.status_code == 200
    body = response.json()
    assert body["platform"] == "onnx_onnxv1"
    assert body["inputs"][0]["datatype"] == "FP32"
    assert body["inputs"][0]["shape"] == [-1, 3, 224, 224]


def test_inference(client):
    data = np.zeros((1, 3, 224, 224), dtype=np.float32).reshape(-1).tolist()
    response = client.post(
        f"/v2/models/{MODEL_NAME}/infer",
        json={"id": "test-1", "inputs": [{
            "name": "input", "shape": [1, 3, 224, 224],
            "datatype": "FP32", "data": data
        }]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["outputs"][0]["shape"] == [1, 1000]
    assert len(body["outputs"][0]["data"]) == 1000


def test_wrong_model_is_404(client):
    assert client.get("/v2/models/not-this-model").status_code == 404


def test_reject_wrong_shape(client):
    response = client.post(
        f"/v2/models/{MODEL_NAME}/infer",
        json={"inputs": [{
            "name": "input", "shape": [1, 3, 32, 32],
            "datatype": "FP32", "data": [0.0] * (1 * 3 * 32 * 32)
        }]},
    )
    assert response.status_code == 400



def test_reject_nan(client):
    import json

    data = [0.0] * (3 * 224 * 224)
    data[0] = float("nan")

    payload = {
        "inputs": [{
            "name": "input",
            "shape": [1, 3, 224, 224],
            "datatype": "FP32",
            "data": data,
        }]
    }

    response = client.post(
        f"/v2/models/{MODEL_NAME}/infer",
        content=json.dumps(payload, allow_nan=True),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 400
    assert "finite" in response.json()["error"]
