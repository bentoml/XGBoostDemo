import bentoml
import numpy as np
import numpy.typing as npt
from bentoml.models import BentoModel
from pydantic import Field
from bentoml.validators import Shape, DType
from typing import Annotated

demo_image = bentoml.images.PythonImage(python_version="3.11") \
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

    @bentoml.api(batchable=True)
    def predict(
        self,
        input_data: Annotated[npt.NDArray[np.float64], Shape((-1, 4)), DType("float64")] = Field(default=[[0.1, 0.4, 0.2, 1.0]])
    ) -> np.ndarray:
        with bentoml.monitor("iris_bst") as mon:
            mon.log_batch(input_data[:,0], name="sepal length", role="feature", data_type="numerical")
            mon.log_batch(input_data[:,1], name="sepal width", role="feature", data_type="numerical")
            mon.log_batch(input_data[:,2], name="petal length", role="feature", data_type="numerical")
            mon.log_batch(input_data[:,3], name="petal width", role="feature", data_type="numerical")

            preds = self.model.predict(input_data)

            mon.log_batch(preds, name="species", role="prediction", data_type="numerical")
            return [target_names[i] for i in preds]
