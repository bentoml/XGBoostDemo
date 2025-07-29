import bentoml


with bentoml.SyncHTTPClient("http://localhost:3000") as client:
    res = client.predict([[6.5, 3.0, 5.8, 2.2]])[0]
    print("response:", res)
