from langchain_openai import ChatOpenAI


def retrieve_documents(vectordb, question: str, k: int = 3):
    retriever = vectordb.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(question)


def build_prompt(question: str, docs):
    context_parts = []

    for i, doc in enumerate(docs, start=1):
        page = doc.metadata.get("page", "未知")
        source = doc.metadata.get("source", "未知")
        content = doc.page_content

        context_parts.append(
            f"[來源{i}]\n檔案: {source}\n頁碼: {page}\n內容:\n{content}"
        )

    context_text = "\n\n".join(context_parts)

    prompt = f"""
你是一個嚴謹的 PDF 文件問答助手。

請遵守以下規則：
1. 只能根據提供的文件內容回答。
2. 不可自行補充文件外的知識。
3. 如果文件中找不到答案，請明確回答：「我無法從提供的 PDF 內容中找到答案」。
4. 回答請使用繁體中文。
5. 回答要簡潔、清楚、有條理。

以下是文件內容：
{context_text}

使用者問題：
{question}
"""
    return prompt


def generate_answer(question: str, docs):
    prompt = build_prompt(question, docs)

    llm = ChatOpenAI(
        model="gpt-4.1-mini",
        temperature=0,
    )
    response = llm.invoke(prompt)
    return response.content