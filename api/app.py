from fastapi import FastAPI,UploadFile,File
from src.utils import predict
import shutil

app = FastAPI()

@app.get("/")
def home():
    return {"message":"Brain Tumor Detection API"}

@app.post("/predict")

async def tumor_predict(file:UploadFile = File(...)):

    path = "temp.jpg"

    with open(path,"wb") as buffer:
        shutil.copyfileobj(file.file,buffer)

    result = predict(path)

    return {"prediction":result}