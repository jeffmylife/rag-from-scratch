from typing import Optional


MODEL_PROVIDER_MAP = {
    'gpt': 'openai',
    'o1': 'openai',
    'claude': 'anthropic',
    'gemini': 'google',
    'palm': 'google',
    'mistral': 'mistral',
    'mixtral': 'mistral',
    'llama': 'meta',
    'command': 'cohere',
}


def detect_provider(model_name: str) -> Optional[str]:
    if '/' in model_name:
        return None
    
    model_lower = model_name.lower()
    
    for prefix, provider in MODEL_PROVIDER_MAP.items():
        if model_lower.startswith(prefix):
            return provider
    
    return None


def format_model_name(model_name: str) -> str:
    if '/' in model_name:
        return model_name
    
    provider = detect_provider(model_name)
    
    if provider:
        return f"{provider}/{model_name}"
    
    return model_name


def get_model_display_name(model_name: str) -> str:
    if '/' in model_name:
        provider, model = model_name.split('/', 1)
        return f"{model} ({provider})"
    return model_name
