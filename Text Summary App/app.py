# fast api

from fastapi import FastAPI, Request
from pydantic import BaseModel
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re
from fastapi.templating import Jinja2Templates # To display UI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

## Initialize the FastAPI app

app = FastAPI(title="Text Summarizer App", description="Text Summarization with T5", version ="1.0")

## Mount the CSS file separately 
app.mount("/static", StaticFiles(directory="static"), name="static")
# model and tokenizer
model = T5ForConditionalGeneration.from_pretrained("../final_model")
tokenizer = T5Tokenizer.from_pretrained("../final_model")

# define the device

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

model.to(device)


#templating with Jinja

templates = Jinja2Templates(directory=".")

# Input schema for dialogue => string

class DialogueFormat(BaseModel):
    dialogue : str


def clean_data(text):
    text = re.sub(r"\r\n", " ", text) # lines
    text = re.sub(r"\s+", " ", text) #spaces
    text = re.sub("<.*?>", " ", text) # HTML
    text.strip().lower()
    return text

## Test the core logic for summarization
def summarize_dialogue(dialogue : str) -> str:
    dialogue = clean_data(dialogue) # clean_data

    #tokenize
    inputs = tokenizer(
        dialogue, padding="max_length", max_length = 512, truncation=True, return_tensors= "pt").to(device)
    
    #generate summary => token_ids
    model.to(device)
    targets = model.generate(
        input_ids = inputs["input_ids"],
        attention_mask = inputs["attention_mask"],
        max_length = 150,
        num_beams = 4,
        early_stopping = True
    )
    

    #convert token_ids to text => decoding
    summary = tokenizer.decode(targets[0], skip_special_tokens = True) # EOS, SEP
    return summary


#API endpoints

@app.post("/summarize/")
async def summarize(dialogue_input: DialogueFormat):
    clean_dialogue = clean_data(dialogue_input.dialogue)
    summary = summarize_dialogue(clean_dialogue)
    return {"summary": summary}


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html", 
        {"request": request})