**📚 ThemeMiner: Document Analysis and RAG Chatbot**

ThemeMiner is a powerful Streamlit application designed for sophisticated document analysis. It allows users to upload PDF and TXT files, automatically generate semantic themes using clustering, and provides a Retrieval-Augmented Generation (RAG) chatbot for asking specific questions about the content.

The RAG chatbot leverages the power of the Groq API for rapid inference and automatically cites sources in IEEE format, ensuring trustworthy, grounded answers.



**✨ Features**

Document Upload: Securely upload multiple PDF and TXT documents.

Theme Identification: Uses K-Means clustering on document embeddings to automatically discover and summarize the key thematic areas within your content.

Intelligent Chatbot (RAG): Ask complex questions about your uploaded documents.

IEEE Citations: All answers are grounded in the context and include automatic citations ([1], [2]...) linking back to the source file and page number.

Powered by Groq: Utilizes the high-speed Llama 3.1 model via the Groq API for near-instantaneous response generation.




**⚙️ Local Setup and Installation**

Follow these steps to run the application locally on your machine.

Prerequisites

Python 3.9+

Git (for cloning)


1. Clone the Repository

git clone [https://github.com/YOUR_USERNAME/ThemeMiner.git](https://github.com/YOUR_USERNAME/ThemeMiner.git)
cd ThemeMiner




2. Set up Virtual Environment

It is highly recommended to use a virtual environment to manage dependencies:

python3 -m venv venv
source venv/bin/activate  # On macOS/Linux
**# .\venv\Scripts\activate   # On Windows




3. Install Dependencies

Install all required Python packages using the generated requirements.txt file:

pip install -r requirements.txt


Note: If you encounter sqlite3 errors on Linux, ensure you add pysqlite3-binary to your requirements.txt and the necessary imports in app.py.




4. Configure API Key

The application requires a Groq API Key for the LLM operations.

Sign up for a key at Groq Developer Console.

Create a file named .env in the root of the ThemeMiner directory.

Add your API key in the following format: 

.env


GROQ_API_KEY="gsk_your_personal_groq_key_here"




5. Run the Application

Start the Streamlit application from your terminal:

streamlit run app.py


This will open the application in your web browser.



**☁️ Deployment (Streamlit Community Cloud)**

This application is designed to be deployed effortlessly on Streamlit Community Cloud.

Push to GitHub: Ensure all files (app.py, backend_utils.py, requirements.txt, and README.md) are pushed to your public GitHub repository.

Set Secrets: When deploying the app on the Streamlit Cloud dashboard, go to Advanced Settings and set the GROQ_API_KEY secret.


Secrets configuration on Streamlit Cloud
GROQ_API_KEY = "gsk_..."


Deploy: Select your repository and click "Deploy!".

**📄 License**

This project is licensed under the MIT License.
