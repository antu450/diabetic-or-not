import gradio as gr
import pandas as pd
import pickle


with open("diabetes_model.pkl", "rb") as f:
    model = pickle.load(f)


def predict(Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age):
    input_df = pd.DataFrame([[Pregnancies, Glucose, BloodPressure, SkinThickness,
                               Insulin, BMI, DiabetesPedigreeFunction, Age]],
                            columns=["Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
                                     "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"])
    result = model.predict(input_df)[0]
    return "Diabetic" if result == 1 else "Not Diabetic"


inputs = [
    gr.Number(label="Pregnancies", value=1),
    gr.Number(label="Glucose",value=120),
    gr.Number(label="Blood Pressure",value=70),
    gr.Number(label="Skin Thickness", value=20),
    gr.Number(label="Insulin", value=80),
    gr.Number(label="BMI", value=25.0),
    gr.Number(label="Diabetes Pedigree Function", value=0.5),
    gr.Number(label="Age", value=30),
]


app = gr.Interface(
    fn=predict,
    inputs=inputs,
    outputs="text",
    title="Diabetes Predictor",
    description="Enter patient health metrics to predict diabetes outcome.",
)


app.launch()