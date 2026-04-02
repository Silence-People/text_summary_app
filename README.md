# 📝 Text Summarizer — T5 + FastAPI

A web application that summarizes text using a fine-tuned **T5-small** transformer model, served through a **FastAPI** backend with a clean frontend interface.

---

## 🚀 Features

- Summarizes plain text input using a T5-small transformer model
- REST API built with FastAPI
- Clean and simple web interface
- Model training and inference are separated for clean architecture

---

## 🗂️ Project Structure

```
input-summarizer/
│
├── final_model         # Saved Model Weights (after training)
│            # T5 model training script
├── model_training  
|    ├── train.py 
     ├── data/          # Data for training  
     ├── results/       # Results on various checkpoints while training     
│
├── Text Summary App/
│   ├── app.py           # FastAPI application
│   ├── index.html/        # HTML templates
│   └── static/           # CSS and static assets
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/your-username/text-summarizer.git
cd text-summarizer
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model (You need to have the data separately)
```bash
cd model_training
python train_model.py
```
This will save the trained model to `final_model/`.

### 4. Run the app
```bash
cd app
uvicorn app:app --reload
```

Visit `http://127.0.0.1:8000` in your browser.

---

## 🧠 Model Details

| Property | Value |
|----------|-------|
| Base Model | `google/t5-small` |
| Task | Text Summarization |
| Framework | Hugging Face Transformers |



---

## ⚠️ Known Limitations

- **T5-small** is a lightweight model — summaries may not always be concise
- Struggles with **dialogue-based text** (may miss disagreements or nuance between speakers)
- For better results, consider upgrading to `facebook/bart-large-cnn` or `philschmid/bart-large-cnn-samsum` for dialogue

---

## 🛠️ Tech Stack

- [FastAPI](https://fastapi.tiangolo.com/)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- [PyTorch](https://pytorch.org/)
- Python 3.x

---

## 📋 Requirements

```
fastapi
uvicorn
transformers
torch
```

---

## 🔮 Future Improvements

- [ ] Swap T5-small for a larger summarization model
- [ ] Add support for PDF uploads
- [ ] Deploy to Hugging Face Spaces
- [ ] Add summary length control slider in the UI