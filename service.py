import numpy as np

import bentoml
from bentoml.models import BentoModel

demo_image = bentoml.images.Image(python_version="3.11") \
    .python_packages("xgboost", "scikit-learn")

target_names = ['setosa', 'versicolor', 'virginica']

@bentoml.service(
    image=demo_image,
    resources={"cpu": "2"},
    traffic={"timeout": 10},
)
class IrisClassifier:
    bento_model = BentoModel("iris_bst:latest")

    def __init__(self):
        self.model = bentoml.xgboost.load_model(self.bento_model)

    @bentoml.api
    def predict(self, input_data: np.ndarray) -> list[str]:
        preds = self.model.predict(input_data)
        return [target_names[i] for i in preds]
