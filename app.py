from fastapi import FastAPI, Request
from typing import Optional
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from uvicorn import run as app_run
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
load_dotenv()

from src.pipeline.prediction_pipeline import PredictionPipeline
from src.pipeline.train_pipeline import TrainPipeline
from src.constant.application import *

import warnings
warnings.filterwarnings('ignore')

app = FastAPI()

templates = Jinja2Templates(directory='templates')

origins = ["*"]

app.mount("/static", StaticFiles(directory="static"), name="static")

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================
# Form Class
# ==============================
class DataForm:
    def __init__(self, request: Request):
        self.request: Request = request
        self.text: Optional[str] = None

    async def get_text_data(self):
        form = await self.request.form()
        self.text = form.get('input_text')


# ==============================
# Train Route
# ==============================
@app.get("/train")
async def trainRouteClient():
    try:
        train_pipeline = TrainPipeline()
        train_pipeline.run_pipeline()
        return Response("Training successful !!")
    except Exception as e:
        return Response(f"Error Occurred! {e}")


# ==============================
# Home Page
# ==============================
@app.get("/")
async def homeRouteClient(request: Request):
    try:
        return templates.TemplateResponse(
            "index.html",
            {"request": request, "context": "Rendering"},
        )
    except Exception as e:
        return Response(f"Error Occurred! {e}")


# ==============================
# Prediction Page (GET)
# ==============================
@app.get("/predict")
async def predictPageRouteClient(request: Request):
    try:
        return templates.TemplateResponse(
            "prediction.html",
            {"request": request, "context": False},
        )
    except Exception as e:
        return Response(f"Error Occurred! {e}")


# ==============================
# Prediction (POST)
# ==============================
@app.post("/predict")
async def predictRouteClient(request: Request):
    try:
        form = DataForm(request)
        await form.get_text_data()

        input_text = form.text or ""
        input_data = [input_text]

        print(f"Input text: {input_text}")

        prediction_pipeline = PredictionPipeline()
        prediction = prediction_pipeline.run_pipeline(input_data=input_data)

        # Agar list return ho raha hai
        try:
            result = prediction[0]
        except:
            # Agar DataFrame return ho raha hai
            result = prediction.iloc[0][0]

        print(f"Prediction: {result}")

        return templates.TemplateResponse(
            "prediction.html",
            {"request": request, "context": True, "prediction": result}
        )

    except Exception as e:
        return {"status": False, "error": f"{e}"}


# ==============================
# Run Server
# ==============================
if __name__ == "__main__":
    app_run(app, host=APP_HOST, port=APP_PORT)
