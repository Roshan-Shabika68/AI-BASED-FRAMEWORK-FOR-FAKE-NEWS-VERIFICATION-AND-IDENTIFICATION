# Fake News Detection using Machine Learning 📰

## 📌 Project Overview
This project focuses on detecting fake news based on textual content entered by the user using machine learning techniques. The system processes news data, applies Natural Language Processing (NLP), and predicts whether the news is real or fake. A user-friendly web application is built using Flask for real-time verification.

## 🚀 Technologies Used
**Programming Language:** Python  

**Libraries & Tools:**  
- NumPy  
- Pandas  
- Scikit-learn  
- Flask  
- Joblib  
- HTML  
- CSS  

## 🧠 Machine Learning Model Implemented
The following techniques were used and evaluated:

- TF-IDF Vectorization  
- Logistic Regression  

## ⚙️ Data Preprocessing Steps
- Text cleaning using regular expressions and string processing  
- Removal of punctuation and unwanted characters  
- Feature extraction using TF-IDF Vectorizer  
- Train-test split for model evaluation  

## 📊 Model Evaluation Metrics
Model performance is evaluated using:

- Accuracy Score  
- Classification Report  
- Confusion Matrix  

## 📂 Project Structure

Fake_News_detection/  
│  
├── model/  
│   ├── fake_news_model.pkl  
│   └── tfidf_vectorizer.pkl  
│  
├── static/  
│   └── style.css  
│  
├── templates/  
│   ├── index.html  
│   ├── check.html  
│   └── result.html  
│  
├── app.py  
├── requirements.txt  
└── README.md  

## ▶️ How to Run the Project

### Clone the repository
```bash
git clone https://github.com/your-username/Fake_News_detection.git
cd Fake_News_detection
Install dependencies
pip install -r requirements.txt
Run the Flask app
python app.py
🧪 Model Training

The machine learning model was trained using Google Colab. After training, the Logistic Regression model and TF-IDF vectorizer were saved as .pkl files and integrated into the Flask application for real-time prediction.

🎯 Key Features
Predicts whether news is real or fake
Real-time news verification through web interface
Lightweight and fast prediction system
Suitable for academic and placement projects
📌 Dataset

The dataset contains news articles and headlines where:

Input column represents news text/content
Target column represents whether the news is real or fake

Dataset sources can be referenced from Kaggle or publicly available fake news datasets.

👤 Author

Roshan Shabika M J

📜 License

This project is licensed under the MIT License.
