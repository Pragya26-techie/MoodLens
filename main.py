from fastapi import FastAPI
import re
from pydantic import BaseModel,Field
from keras.models import load_model
import pickle
from contextlib import asynccontextmanager
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi import HTTPException
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

# @app.get('/')
# def greet():
#     return {'Hello prag'}

"""
1.we r going to make some constant like:
A.Model Path(BiGru)
B.Tokenizer Path
C.Max Sequence Length
D.Emotion labels
E. Emotion emojis
"""
#A. Model Path (BiGRU)
model_path = "Artifacts/BiGRU_Model_v2.keras"

#B.Tokenizer Path
tokenizer_path = "Artifacts/tokenizer.pkl"

#C.Max sequence length
max_sequence_length = 50

#D:Emotion labels
emotion_labels = ['sadness', 'joy', 'love', 'anger', 'fear', 'surprise']

#E.Emotion_emojis:
EMOTION_EMOJIS = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
}

""" 
2.Preprocess the upcoming text
Cleans raw text so it matches the format used while training.
A. Convert the text to lowercase. -done
B. Remove apostrophes (e.g can't -> cant). -done
C. Remove Special Characters and Punctuation. -done
D. Remove extra spaces -done
"""
def preprocess_text(text: str)->str:
    text = text.lower()
    text = re.sub(r"'","",text)
    text = re.sub(r"[^a-z0-9\s]"," ",text)
    text = re.sub(r"\s+"," ",text).strip()
    return text

""" 
3.Request and Response Schemas
A.Text Input ->Input Schema the text sent by user.
B. Prediction Response ->output schema the emotion to predict
C.Health Response(server health check)
"""

class TextInput(BaseModel):
    text:str = Field(            #string format me text aayega
        ...,
        min_length = 1,
        max_length = 2000,
        description = "The sentence to analyze",
        json_schema_extra = {"example":"I feel so happy and excited"})

class PredictionResponse(BaseModel):
    text:str  ## string format me text aayega
    predicted_emotion:str  ##emotion like fear anger sad kon si emotion aa rhi hai
    confidence:float  ##kitni probability thi emotions like fear,joy ,sad ki aane ki hai
    all_probabilities: dict[str,float] #dictionary format with string value like "anger" with float value like 0.5..0.6

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool

""" 
4.Model Loading and LifeSpan Management
Load the model and tokenizzer once the server starts up.
"""

dl_model = {}
@asynccontextmanager
async def lifespan(app: FastAPI): ##1 se zyada kaam ek sath
    print('Loading the model and tokenizer..')
    dl_model["BiGRU"] = load_model(model_path)           #BiGRU model
    with open(tokenizer_path,'rb') as file:
        dl_model["Tokenizer"] = tokenizer = pickle.load(file)
    print('Model ar loaded successfully...')

    yield #Pause, Model is loaded and server is running and at this point model wait karega for request. 
    dl_model.clear() #Ek baar server bnd ho gya uske baad model ko memory se hata do

""" 
5.Mount the static files to the FastAPI App
A.Enable CORS(Cross-Origin Resource Sharing) to allow requests from different origins
"""
app = FastAPI(
    lifespan = lifespan
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials = True,
    allow_methods = ["*"],
    allow_headers=["*"]
)

app.mount('/static',StaticFiles(directory="static"),name="static")


""" 
6.API Endpoints.
A.Sever UI at homepage('/)
B.Health Check Endpoint('/health')
C.Predict Emotion Endpoint('/predict')
"""
@app.get('/',include_in_schema=False)
def server_ui():
    return FileResponse('static/index.html')

#B.Health Check Endpoint('/health)
@app.get('/health',response_model = HealthResponse)
def health_check():
    return HealthResponse(status = "Server is running",model_loaded=bool(dl_model))

#C.Predict Emotion eNDPOINT('/PREDICT)
@app.post('/predict',response_model=PredictionResponse)
def predict_emotion(text_input: TextInput):
    #1.Cleans the input sentences-lowercase,punctuation,spl_char etc.
    #2.Convert the words into numeric using tokenizer.
    #3. pad the sequence to ensure uniform length
    #4 Run prediction using BiGRU model.
    #5.Return the top predicted emotion and full probability breakdown.
    BiGRU_model  = dl_model.get("BiGRU")
    tokenizer_model = dl_model.get("Tokenizer")

    if BiGRU_model is None or tokenizer_model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet. Please try again later.")
    #1.
    cleaned_text = preprocess_text(text_input.text)

    #2. and 3.
    tokenized_text = tokenizer_model.texts_to_sequences([cleaned_text])
    padded_sequence = pad_sequences(
        tokenized_text,
        maxlen = max_sequence_length,
        padding = "post",
        truncating="post"
    )

    probabilites = BiGRU_model.predict(padded_sequence)[0]  #0th index pe jo value hai wo actual value hogi thats why we use [0]
    top_emotion_index = int(np.argmax(probabilites))
    all_probabilities  = {
        label: float(prob) for prob,label in zip(probabilites,emotion_labels) #dict comprehension for mapping key valu pair.

    }

    return PredictionResponse(
        text = text_input.text,
        predicted_emotion = emotion_labels[top_emotion_index],
        confidence = float(probabilites[top_emotion_index]), 
        all_probabilities = all_probabilities
    )


