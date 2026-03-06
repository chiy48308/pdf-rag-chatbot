# 📄 PDF RAG ChatBot

一個基於 **LLM + RAG (Retrieval-Augmented Generation)** 的 PDF 問答系統。  
使用者可以上傳 PDF 文件，系統會建立向量索引，並透過語意搜尋與 LLM 生成答案，同時提供來源段落。

---

# 功能特色

- 📄 上傳 PDF 並建立向量索引
- 🔍 使用向量檢索 (Vector Search) 找出最相關段落
- 🤖 使用 LLM 生成回答
- 📑 回答附帶來源段落 (Source Reference)
- ⚡ Streamlit Web UI 即時互動

---

# 系統架構

本系統採用 **RAG (Retrieval-Augmented Generation)** 架構：

1. **Retrieval**
   - 將 PDF 切分為多個文本段落
   - 轉換為向量並存入 Chroma Vector DB
   - 使用語意搜尋找出最相關的 Top-K chunks

2. **Augmented**
   - 將檢索到的文本加入 Prompt 作為上下文

3. **Generation**
   - 使用 LLM (gpt-4.1-mini) 生成最終答案

---

# Architecture

---

# 🖥 Demo UI

使用 **Streamlit** 提供 Web 介面：

- 上傳 PDF
- 建立索引
- 輸入問題
- 顯示回答與來源

```
http://localhost:8501
```

---

# 🧰 Tech Stack

| 技術 | 用途 |
|-----|-----|
| Python | Backend |
| Streamlit | Web UI |
| LangChain | LLM Pipeline |
| OpenAI API | Embeddings + LLM |
| Chroma | Vector Database |

---

# 📂 Project Structure

```

pdf-rag-chatbot
│
├── app.py                # Streamlit UI
├── config.py             # 專案設定
├── .env                  # OpenAI API Key
│
├── rag
│   ├── loader.py         # PDF 載入
│   ├── splitter.py       # 文本切分
│   ├── vectorstore.py    # 向量資料庫
│   └── qa.py             # 問答流程
│
├── uploads               # 上傳 PDF
├── chroma_db             # 向量資料庫
│
└── requirements.txt
