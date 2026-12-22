import os
from locust import HttpUser, task, between

MODEL_NAME = os.getenv("MODEL_NAME", "mobilenetv3-small")

TENSOR = [0.0] * (3 * 224 * 224)

BODY = {
    "id": "locust",
    "inputs": [{
        "name": "pixel_values",
        "shape": [1, 3, 224, 224],
        "datatype": "FP32",
        "data": TENSOR,
    }],
}


class InferenceUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task
    def infer(self):
        with self.client.post(
            f"/v2/models/{MODEL_NAME}/infer",
            json=BODY,
            name="/v2/models/{model_name}/infer",
            catch_response=True,
        ) as response:
            if response.status_code != 200:
                response.failure(
                    f"HTTP {response.status_code}: {response.text[:200]}"
                )
                return

            try:
                result = response.json()
                outputs = result["outputs"]
                output = outputs[0]

                if output["shape"] != [1, 1000]:
                    response.failure(
                        f"Unexpected output shape: {output['shape']}"
                    )
                elif len(output["data"]) != 1000:
                    response.failure(
                        f"Unexpected output length: {len(output['data'])}"
                    )
                else:
                    response.success()

            except (ValueError, KeyError, IndexError, TypeError) as error:
                response.failure(f"Invalid inference response: {error}")
