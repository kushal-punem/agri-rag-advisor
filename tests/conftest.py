"""
Shared test setup. The tests need no network access and no API keys.

A dummy Groq key is set before anything imports the backend, so no test can
make a real (quota-using) Groq call even if a .env file with a real key exists:
load_dotenv() never overrides a variable that is already set.
"""
import os

os.environ["GROQ_API_KEY"] = "gsk_dummy_key_for_tests"
