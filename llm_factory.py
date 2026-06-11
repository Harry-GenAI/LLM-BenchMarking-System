from langchain_openai import ChatOpenAI
from langchain_aws import ChatBedrock
from dotenv import load_dotenv
import os


load_dotenv()

def call_llm(model_name:str):
    """
    This function will return different model api's
    as per name mentioned.
    """
    if model_name=="gpt_mini":
        model = ChatOpenAI(
            model="gpt-4o-mini",
            temperature=0
        )

        return model
    
    elif model_name=="gpt_pro":
        model = ChatOpenAI(
            model="gpt-4o",
            temperature=0
        )

        return model
    
    else:
        model = ChatBedrock(
            model_id = "anthropic.claude-3-haiku-20240307-v1:0",
            model_kwargs={"temperature": 0}
        )

        return model
