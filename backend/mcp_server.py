"""
mcp_server.py — MCP server exposing weather and soil tools for AI Crop Doctor.
"""
import os
import requests
from dotenv import load_dotenv
from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

load_dotenv()
weather_api_key = os.getenv("OPENWEATHER_API_KEY")

mcp = FastMCP("crop-doctor-tools")


SOIL_DATABASE = {
    "lucknow": "Alluvial soil, rich in potash but poor in phosphorus",
    "punjab": "Loamy to sandy loam, good for wheat and rice",
    "maharashtra": "Black cotton soil, retains moisture well",
    "kerala": "Laterite soil, acidic in nature",
    "gujarat": "Sandy loam to clay loam, moderate fertility",
    "rajasthan": "Sandy and arid soil, low organic matter",
    "karnataka": "Red laterite soil, slightly acidic",
    "andhra pradesh": "Black and red loamy soil",
    "tamil nadu": "Red loam and alluvial, varies by region",
    "west bengal": "Alluvial soil, good for paddy cultivation",
    "uttar pradesh": "Alluvial soil of the Gangetic plain, fertile but often low in nitrogen",
    "haryana": "Alluvial soil, loam to sandy loam, sandier in the south-west",
    "himachal pradesh": "Mountain and hill soils, loamy and rich in organic matter, often acidic",
    "jammu and kashmir": "Mountain soils, with karewa (old lake-bed) soils in the Kashmir valley",
    "kashmir": "Mountain soils, with karewa (old lake-bed) soils in the Kashmir valley",
    "telangana": "Red sandy soils and black cotton soils",
    "madhya pradesh": "Black cotton soil on the Malwa plateau, red and yellow soils in the east",
}

DEFAULT_SOIL = "Standard Loamy Soil"


OPENWEATHER_URL = "https://api.openweathermap.org/data/2.5/weather"


def location_candidates(location: str) -> list[str]:
    """Location strings to try with OpenWeatherMap, most specific first.

    OpenWeatherMap only understands "city", "city, country" or US "city, state,
    country". So "Bangalore, Karnataka, India" is not found, while
    "Bangalore, India" is. Falls back to "city, country", then "city".
    """
    parts = [part.strip() for part in location.split(",") if part.strip()]
    if not parts:
        return []
    candidates = [", ".join(parts)]
    if len(parts) > 2:
        candidates.append(f"{parts[0]}, {parts[-1]}")
    if len(parts) > 1:
        candidates.append(parts[0])
    return candidates


def _fetch_weather(query: str):
    """Current weather JSON for one location string, or None if OpenWeatherMap doesn't know it."""
    # params= URL-encodes the location (e.g. '&', '#', spaces), and HTTPS keeps
    # the API key off the wire in plaintext.
    #
    # Error messages must never include the request URL: it contains the API
    # key (appid=...), and requests puts the full URL into its exception text,
    # which would then be written to the backend logs. Hence `from None` below.
    try:
        response = requests.get(
            OPENWEATHER_URL,
            params={"q": query, "appid": weather_api_key, "units": "metric"},
            timeout=10,
        )
    except requests.RequestException as e:
        raise ToolError(f"Could not reach OpenWeatherMap ({type(e).__name__}).") from None

    if response.status_code == 401:
        raise ToolError("OpenWeatherMap rejected the API key (HTTP 401). New keys can take a while to activate.")
    if response.status_code == 404:
        return None
    if not response.ok:
        raise ToolError(f"OpenWeatherMap request failed with HTTP {response.status_code}.")
    try:
        return response.json()
    except ValueError:
        raise ToolError("OpenWeatherMap returned a response that isn't JSON.") from None


@mcp.tool()
def get_weather(location: str) -> str:
    """Fetches current weather condition for a given location.
    Args:
        location: City, optionally with state and country, e.g. "Nashik, Maharashtra, India"
    Returns:
        A short human-readable weather summary, naming the place that was matched.
    Raises:
        An error if no OpenWeatherMap API key is configured, the location is not
        found, or the request fails. The caller treats this as "weather
        unavailable" instead of receiving made-up conditions.
    """
    if not weather_api_key:
        raise ToolError("OPENWEATHER_API_KEY is not configured.")

    candidates = location_candidates(location)
    for query in candidates:
        res = _fetch_weather(query)
        if res is not None:
            break
    else:
        raise ToolError(f"Location not found by OpenWeatherMap: tried {candidates!r}")

    try:
        temp = res["main"]["temp"]
        humidity = res["main"]["humidity"]
        desc = res["weather"][0]["description"]
        place = ", ".join(p for p in (res.get("name"), res.get("sys", {}).get("country")) if p)
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise ToolError(f"Unexpected OpenWeatherMap response: {type(e).__name__}: {e}") from None
    return f"Weather for {place}: Temperature: {temp}°C, Humidity: {humidity}%, Condition: {desc.capitalize()}"


@mcp.tool()
def get_soil_condition(location: str) -> str:
    """Look up the soil type for a given Indian state or city.
    Args:
        location: City and/or state, e.g. "Nashik, Maharashtra, India"
    Returns:
        A short description of the typical local soil type.
        Falls back to a generic default if the location isn't in the lookup table.
    """
    # Check each comma-separated part, most specific first, so a city in the
    # table wins over its state, and an unlisted city falls back to its state.
    for part in location.lower().split(","):
        soil = SOIL_DATABASE.get(part.strip())
        if soil:
            return soil
    return DEFAULT_SOIL


if __name__ == "__main__":
    mcp.run(transport="stdio")