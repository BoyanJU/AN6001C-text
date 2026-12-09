import joblib
import gradio as gr
model = joblib.load("/content/model.pkl")
cv = joblib.load("/content/cv.pkl")
def predict(headline):
  q=cv.transform([headline])
  y_pred=model.predict(q)
  return y_pred
iface= gr.Interface(fn=predict, inputs="text", outputs="text")
iface.launch(server_name="0.0.0.0")
