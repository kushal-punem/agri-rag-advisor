import pytest
import requests
from fastmcp.exceptions import ToolError

import mcp_server
from mcp_server import DEFAULT_SOIL, get_soil_condition, get_weather, location_candidates

# FastMCP may wrap decorated tools; .fn is the plain function where it does.
soil = getattr(get_soil_condition, "fn", get_soil_condition)
weather = getattr(get_weather, "fn", get_weather)

FAKE_KEY = "fake-openweather-key-123"


# --- soil ---

def test_soil_matches_city_before_state():
    assert soil("Lucknow, Uttar Pradesh, India") == mcp_server.SOIL_DATABASE["lucknow"]


def test_soil_falls_back_to_state():
    assert soil("Nashik, Maharashtra, India") == mcp_server.SOIL_DATABASE["maharashtra"]


def test_soil_ignores_case_and_whitespace():
    assert soil("  KERALA ") == mcp_server.SOIL_DATABASE["kerala"]


@pytest.mark.parametrize("location", ["Paris, France", "", ",,"])
def test_soil_default_for_unknown_locations(location):
    assert soil(location) == DEFAULT_SOIL


# --- weather ---

def test_location_candidates_most_specific_first():
    assert location_candidates("Bangalore, Karnataka, India") == [
        "Bangalore, Karnataka, India", "Bangalore, India", "Bangalore"]
    assert location_candidates("Pune, India") == ["Pune, India", "Pune"]
    assert location_candidates(" Lucknow ") == ["Lucknow"]
    assert location_candidates("") == []


class FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code, self._payload = status, payload

    @property
    def ok(self):
        return self.status_code < 400

    def json(self):
        return self._payload


WEATHER_JSON = {"name": "Bengaluru", "sys": {"country": "IN"},
                "main": {"temp": 27.0, "humidity": 47}, "weather": [{"description": "scattered clouds"}]}


@pytest.fixture
def owm(monkeypatch):
    """Fake OpenWeatherMap: answers 404 except for the queries in `known`."""
    calls, known = [], {}

    def fake_get(url, params, timeout):
        calls.append(params["q"])
        return known.get(params["q"], FakeResponse(404))

    monkeypatch.setattr(mcp_server, "weather_api_key", FAKE_KEY)
    monkeypatch.setattr(mcp_server.requests, "get", fake_get)
    return calls, known


def test_weather_falls_back_to_city_and_country(owm):
    calls, known = owm
    known["Bangalore, India"] = FakeResponse(200, WEATHER_JSON)
    result = weather("Bangalore, Karnataka, India")
    assert calls == ["Bangalore, Karnataka, India", "Bangalore, India"]
    assert result.startswith("Weather for Bengaluru, IN:")
    assert "27.0°C" in result and "Scattered clouds" in result


def test_weather_not_found_anywhere(owm):
    with pytest.raises(ToolError, match="Location not found"):
        weather("Hooghly, West Bengal, India")


def test_weather_rejected_key_is_reported_without_the_key(owm):
    calls, known = owm
    known["Pune"] = FakeResponse(401)
    with pytest.raises(ToolError) as info:
        weather("Pune")
    assert "rejected the API key" in str(info.value) and FAKE_KEY not in str(info.value)


def test_weather_network_error_does_not_leak_the_key(monkeypatch):
    def fail(url, params, timeout):
        # requests puts the full URL, including appid=<key>, into its exception text.
        raise requests.ConnectionError(f"Max retries exceeded with url: {url}?appid={params['appid']}")

    monkeypatch.setattr(mcp_server, "weather_api_key", FAKE_KEY)
    monkeypatch.setattr(mcp_server.requests, "get", fail)
    with pytest.raises(ToolError) as info:
        weather("Pune")
    assert FAKE_KEY not in str(info.value)
    assert info.value.__cause__ is None and info.value.__suppress_context__


def test_weather_without_api_key(monkeypatch):
    monkeypatch.setattr(mcp_server, "weather_api_key", None)
    with pytest.raises(ToolError, match="not configured"):
        weather("Pune")
