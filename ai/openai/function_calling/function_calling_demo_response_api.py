import json
import os
from typing import Any, Dict, List

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

api_key = os.environ.get("OPENAI_API_KEY")
if not api_key:
    raise RuntimeError("Missing OPENAI_API_KEY. Set it in your environment or in the workspace .env file before running this demo.")

client = OpenAI(api_key=api_key)


# Example 1
def get_weather(location: str, unit: str = "celsius") -> Dict[str, Any]:
    """Get the current weather in a given location.

    Args:
        location (str): The location to get the weather for.
        unit (str, optional): The unit of temperature. Defaults to "celsius".

    Returns:
        Dict[str, Any]: A dictionary containing the weather information.
    """
    # In a real implementation, you would call a weather API here.
    # For demonstration purposes, we'll return a mock response.

    # Mock response for demonstration purposes
    mock_weather_data = {
        "New York": {"temperature": 22, "condition": "Sunny"},
        "London": {"temperature": 18, "condition": "Cloudy"},
        "Tokyo": {"temperature": 25, "condition": "Rainy"},
    }


    
    weather = mock_weather_data.get(location, {"temperature": 20, "condition": "Sunny"})

    if unit == "fahrenheit":
        weather["temperature"] = weather["temperature"] * 9 / 5 + 32
    
    return {
        "location": location,
        "temperature": weather["temperature"],
        "condition": weather["condition"],
        "unit": unit
    }

def calculate(operation: str, a: float, b: float) -> float:
    """Performs basic artihmetic operations"""
    operations = {
        "add": lambda x, y: x + y,
        "subtract": lambda x, y: x - y,
        "multiply": lambda x, y: x * y,
        "divide": lambda x, y: (
            x / y if y != 0 else "Error: Divizion by zero isn't allowed"
        ),
    }
    return operations.get(operation, lambda x, y: "Error Unknown Operation")(a, b)


def convert_units(value: float, from_unit: str, to_unit: str) -> Dict[str, Any]:
    """Convert between different units"""
    to_meters = {
        "meters": 1,
        "feet": 0.3048,
        "inches": 0.0254,
        "kilometers": 1000,
        "miles": 1609.34,
    }
    if from_unit not in to_meters or to_unit not in to_meters:
        return {"error": "Unsupported unit"}

    value_in_meters = value * to_meters[from_unit]
    converted_value = value_in_meters / to_meters[to_unit]

    return {
        "original_value": value,
        "original_unit": from_unit,
        "converted_value": converted_value,
        "converted_unit": to_unit,
    }




# Function schema for OpenAI model
weather_function_schema = {
    "type": "function",
    "name": "get_weather",
    "description": "Get the weather in a given location.",
    "parameters": {
        "type": "object",
        "properties": {
            "location": {
                "type": "string",
                "description": "The city name like New York, London, or Tokyo."
            },
            "unit": {
                "type": "string",
                "description": "The unit of temperature. Defaults to 'celsius'.",
                "enum": ["celsius", "fahrenheit"]
            }
        },
        "required": ["location"]
    }
}

calculator_function_schema = {
    "type": "function",
    "name": "calculate",
    "description": "Performs basic arithmetic operations.",
    "parameters": {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "description": "The arithmetic operation to perform. Can be 'add', 'subtract', 'multiply', or 'divide'."
            },
            "a": {
                "type": "number",
                "description": "The first number."
            },
            "b": {
                "type": "number",
                "description": "The second number."
            }
        },
        "required": ["operation", "a", "b"]
    }
}

unit_conversion_function_schema = {
    "type": "function",
    "name": "convert_units",
    "description": "Convert between different units.",
    "parameters": {
        "type": "object",
        "properties": {
            "value": {
                "type": "number",
                "description": "The value to convert."
            },
            "from_unit": {
                "type": "string",
                "description": "The unit to convert from."
            },
            "to_unit": {
                "type": "string",
                "description": "The unit to convert to."
            }
        },
        "required": ["value", "from_unit", "to_unit"]
    }
}

def run_conversation(messages: List[Dict[str, str]], functions: List[Dict[str, Any]]) -> str:
    """Run a conversation with function calling."""
    available_functions = {
        "get_weather": get_weather,
        "calculate": calculate,
        "convert_units": convert_units
    }

    # API Call
    response = client.responses.create(
        model="gpt-4o-mini",
        input=messages,
        tools=functions,
        tool_choice="auto"
    )

    tool_call = response.output[0]
    # print(f"Model response: {tool_call.model_dump()}")

    while tool_call.type == "function_call":
        function_name = tool_call.name
        function_args = json.loads(tool_call.arguments)

        # Call the function with the arguments
        function_to_call = available_functions[function_name]
        function_response = function_to_call(**function_args)

        messages.append(tool_call)

        messages.append(
            {
                "type": "function_call_output",
                "call_id": tool_call.call_id,
                "output": json.dumps(function_response)
            }
        )

        response = client.responses.create(
            model="gpt-4o-mini",
            input=messages,
            tools=functions
        )
        
        tool_call = response.output[0]

    # print(f"Messages: {messages}")
    return response.output_text 


def main():
    print("Welcome to the OpenAI Function Calling Demo!")

    print("Weather Lookup")

    message = [
        {
            "role": "user", 
            "content": "If I'm travelling 60 miles, how many kilometers is that? And what's 60 divided by 4? And what is the weather like in London?"
        }
    ]

    result = run_conversation(message, [calculator_function_schema, unit_conversion_function_schema, weather_function_schema])
    print(f"User: {message[0]['content']}")
    print(f"Assistant: {result}")

main()