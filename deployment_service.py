import json
import pickle
import pandas as pd
from flask import Flask, request
from watchdog.events import FileSystemEventHandler, FileModifiedEvent
from watchdog.observers import Observer


class ModelUpdateHandler(FileSystemEventHandler):
    def __init__(self):
        super().__init__()
        with open("model/model.pkl", 'rb') as f:
            self.model = pickle.load(f)
        with open("model/model_features.json", "r") as f:
            self.feature_names = json.load(f)
        self.model_new = None
        self.feature_names_new = None

    def on_modified(self, event: FileModifiedEvent) -> None:
        try:
            if event.src_path.endswith(".pkl"):
                with open(event.src_path, 'rb') as f:
                    self.model_new = pickle.load(f)
                print(f"Model reloaded from {event.src_path}")
        except:
            print(f"Failed to load model from {event.src_path}")

        try:
            if event.src_path.endswith(".json"):
                with open(event.src_path, "r") as f:
                    self.feature_names_new = json.load(f)
                print(f"Model features reloaded from {event.src_path}")
        except:
            print(f"Failed to load model features from {event.src_path}")

        if self.model_new and self.feature_names_new:
            self.model = self.model_new
            self.feature_names = self.feature_names_new

            self.model_new = None
            self.feature_names_new = None


class MyApp(ModelUpdateHandler):
    def __init__(self, name: str) -> None:
        super().__init__()
        self.app = Flask(name)
        self.zipcode_demo_graphics = pd.read_csv("data/zipcode_demographics.csv")

    def monitor_model_updates(self):
        observer = Observer()
        observer.schedule(self, path="model", recursive=True)
        observer.start()
        print(f"model: {self.model}")
        print(f"feature names: {self.feature_names}")

    def model_inference_backend(self, df):
        inputs = df[self.feature_names]
        if len(inputs) == 0:
            results = "Invalid inputs data, please check your data"
            status = "failed"
            status_code = 400
        else:
            results = self.model.predict(inputs).tolist()
            status = "success"
            status_code = 200

        payload = {
            "status": status,
            "results": results,
        }
        print(f"payload: {payload}")
        return payload, status_code

    def model_inference(self):
        @self.app.route("/model_inference", methods=["POST"])
        def model_inference():
            data = request.get_json()
            df = pd.DataFrame(data, index=[0])
            merged_data = df.merge(self.zipcode_demo_graphics, how="left", on="zipcode").drop(columns="zipcode")
            merged_data.dropna(inplace=True)
            payload, status_code = self.model_inference_backend(merged_data)
            return json.dumps(payload), status_code

    def model_inference_with_required_feats(self):
        @self.app.route("/model_inference_with_required_feats", methods=["POST"])
        def model_inference_with_required_feats():
            data = request.get_json()
            df = pd.DataFrame(data, index=[0])
            payload, status_code = self.model_inference_backend(df)
            return json.dumps(payload), status_code

    def run_webhook_server(self):
        self.app.run(host='0.0.0.0', port=6000, debug=False)


if __name__ == '__main__':
    app = MyApp('webhook_server')
    app.monitor_model_updates()
    app.model_inference()
    app.model_inference_with_required_feats()
    app.run_webhook_server()
