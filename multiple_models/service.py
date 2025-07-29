import bentoml
import numpy as np
import numpy.typing as npt
from bentoml.models import BentoModel
from pydantic import Field
from bentoml.validators import Shape, DType
from typing import Annotated

from bentoml.models import BentoModel

target_names = ['setosa', 'versicolor', 'virginica']

demo_image = bentoml.images.PythonImage(python_version="3.11") \
    .python_packages("xgboost", "scikit-learn")


@bentoml.service(
    image=demo_image,
    resources={"cpu": "2"},
    traffic={"timeout": 10},
)
class IrisClassifier:
    bento_model_1 = BentoModel("iris_bst:v1")
    bento_model_2 = BentoModel("iris_bst:v2")

    def __init__(self):
        self.model_1 = bentoml.xgboost.load_model(self.bento_model_1)
        self.model_2 = bentoml.xgboost.load_model(self.bento_model_2)

    @bentoml.api(route="/v1/predict")
    def predict_1(
        self,
        input_data: Annotated[npt.NDArray[np.float64], Shape((-1, 4)), DType("float64")] = Field(default=[[0.1, 0.4, 0.2, 1.0]])
    ) -> np.ndarray:
        rv = self.model_1.predict(input_data)
        return np.asarray(rv)

    @bentoml.api(route="/v2/predict")
    def predict_2(
        self,
        input_data: Annotated[npt.NDArray[np.float64], Shape((-1, 4)), DType("float64")] = Field(default=[[0.1, 0.4, 0.2, 1.0]])
    ) -> np.ndarray:
        rv = self.model_2.predict(input_data)
        return np.asarray(rv)
    
    # Shadow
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

            preds_a = self.model_1.predict(input_data)
            preds_b = self.model_2.predict(input_data)

            # Log both results
            mon.log_batch(preds_a, name="species (model a)", role="prediction", data_type="numerical")
            mon.log_batch(preds_b, name="species (model b)", role="prediction", data_type="numerical")

            # Return model A result
            return [target_names[i] for i in preds_a]
