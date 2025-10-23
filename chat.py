from typing import List, Dict, Optional
from litellm import completion


class ChatService:
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.7):
        self.model = model
        self.temperature = temperature
    
    def chat(self, messages: List[Dict[str, str]]) -> str:
        response = completion(
            model=self.model,
            messages=messages,
            temperature=self.temperature
        )
        return response.choices[0].message.content
    
    def chat_with_context(self, query: str, context_documents: List[str], chat_history: Optional[List[Dict[str, str]]] = None) -> str:
        context = "\n\n".join([f"Document {i+1}:\n{doc}" for i, doc in enumerate(context_documents)])
        
        system_message = {
            "role": "system",
            "content": "You are a helpful assistant. Use the following context documents to answer the user's question. If the answer cannot be found in the context, say so."
        }
        
        context_message = {
            "role": "system",
            "content": f"Context:\n{context}"
        }
        
        user_message = {
            "role": "user",
            "content": query
        }
        
        messages = [system_message, context_message]
        
        if chat_history:
            messages.extend(chat_history)
        
        messages.append(user_message)
        
        return self.chat(messages)
