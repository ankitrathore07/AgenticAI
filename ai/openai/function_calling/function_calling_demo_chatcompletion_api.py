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
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        functions=functions,
        function_call="auto"
    )

    response_message = response.choices[0].message
    # print(f"Model response: {response_message.model_dump()}")

    if response_message.function_call:
        function_name = response_message.function_call.name
        function_args = json.loads(response_message.function_call.arguments)

        # Call the function with the arguments
        function_to_call = available_functions[function_name]
        function_response = function_to_call(**function_args)

        messages.append(response_message.model_dump())

        messages.append(
            {
                "role": "function",
                "name": function_name,
                "content": json.dumps(function_response)
            }
        )

        second_response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages
        )
        # print(f"Second model response: {second_response.choices[0].message.model_dump()}")
        # print(f"Messages: {messages}")
        return second_response.choices[0].message.content
    return response_message.content


def main():
    print("Welcome to the OpenAI Function Calling Demo!")

    print("Weather Lookup")

    weather_messages = [
        {"role": "user", "content": "What is the weather like in London and Tokyo?"}
    ]

    # result = run_conversation(weather_messages, [weather_function_schema])
    # print(f"User: {weather_messages[0]['content']}")
    # print(f"Assistant: {result}")

    print("\nCalculator Example")
    calc_messages = [
        {
            "role": "user", 
            "content": "What is 25 multiplied by 4? Also convert 100 feet to meters."
        }
    ]

    result = run_conversation(calc_messages, [calculator_function_schema, unit_conversion_function_schema, weather_function_schema])
    print(f"User: {calc_messages[0]['content']}")
    print(f"Assistant: {result}")

main()