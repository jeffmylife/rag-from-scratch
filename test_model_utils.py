import pytest
from model_utils import detect_provider, format_model_name, get_model_display_name


class TestDetectProvider:
    def test_detect_provider_openai_gpt(self):
        assert detect_provider("gpt-4") == "openai"
        assert detect_provider("gpt-3.5-turbo") == "openai"
        assert detect_provider("gpt-4o-mini") == "openai"
    
    def test_detect_provider_openai_o1(self):
        assert detect_provider("o1-preview") == "openai"
    
    def test_detect_provider_anthropic(self):
        assert detect_provider("claude-3-opus") == "anthropic"
        assert detect_provider("claude-2") == "anthropic"
    
    def test_detect_provider_google(self):
        assert detect_provider("gemini-pro") == "google"
        assert detect_provider("palm-2") == "google"
    
    def test_detect_provider_mistral(self):
        assert detect_provider("mistral-large") == "mistral"
        assert detect_provider("mixtral-8x7b") == "mistral"
    
    def test_detect_provider_meta(self):
        assert detect_provider("llama-2-70b") == "meta"
    
    def test_detect_provider_cohere(self):
        assert detect_provider("command-r") == "cohere"
    
    def test_detect_provider_already_prefixed(self):
        assert detect_provider("openai/gpt-4") is None
        assert detect_provider("anthropic/claude-3") is None
    
    def test_detect_provider_unknown(self):
        assert detect_provider("unknown-model") is None
    
    def test_detect_provider_case_insensitive(self):
        assert detect_provider("GPT-4") == "openai"
        assert detect_provider("Claude-3") == "anthropic"


class TestFormatModelName:
    def test_format_model_name_gpt(self):
        assert format_model_name("gpt-4") == "openai/gpt-4"
        assert format_model_name("gpt-4o-mini") == "openai/gpt-4o-mini"
    
    def test_format_model_name_claude(self):
        assert format_model_name("claude-3-opus") == "anthropic/claude-3-opus"
    
    def test_format_model_name_gemini(self):
        assert format_model_name("gemini-pro") == "google/gemini-pro"
    
    def test_format_model_name_already_prefixed(self):
        assert format_model_name("openai/gpt-4") == "openai/gpt-4"
        assert format_model_name("anthropic/claude-3") == "anthropic/claude-3"
    
    def test_format_model_name_unknown(self):
        assert format_model_name("unknown-model") == "unknown-model"


class TestGetModelDisplayName:
    def test_get_model_display_name_with_provider(self):
        assert get_model_display_name("openai/gpt-4") == "gpt-4 (openai)"
        assert get_model_display_name("anthropic/claude-3") == "claude-3 (anthropic)"
    
    def test_get_model_display_name_without_provider(self):
        assert get_model_display_name("gpt-4") == "gpt-4"
        assert get_model_display_name("my-model") == "my-model"
