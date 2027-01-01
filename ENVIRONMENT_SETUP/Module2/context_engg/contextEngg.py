import os #python OS module
from dotenv import load_dotenv #to be able to load .env property file
from langchain_google_genai import ChatGoogleGenerativeAI #To interface with Gemini model
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate #To construct prompt templates

# Load environment variables from the .env file
load_dotenv()

# Initialize the Gemini model
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    api_key=os.getenv("GEMINI_API_KEY"),
)

#Zero Shot Prompting
def contextEngg_prompt():

    #Collect context from user
    topic = input("Enter a topic: ").strip()
    system_role = input("Enter the system role (e.g., 'You are a tutor.'): ").strip()
    audience = input("Enter the target audience (e.g., students, professionals): ").strip()
    tone = input("Enter the desired tone (e.g., formal, friendly, expert): ").strip()
    previous_context = input("Previous context to consider (Optional): ").strip()
    external_information = input("External domain knowledge (Optional): ").strip()
    formatting_requirements = input("Output Formatting requirements (Optional): ").strip()
    
    print("\n -- Generating Enhanced Output Using Context Engineering --")
    
    #Build the prompt template with context
    template = """

    you are a {system_role}. Audience: {audience}. Tone: {tone}. Previous Context: {previous_context}. External Information: {external_information}. Formatting Requirements: {formatting_requirements}.
    Your goal is to provide a comprehensive and contextually relevant explanation of the topic: {topic}.
    """
    
    prompt = PromptTemplate(
        input_variables=["system_role", "audience", "tone", "previous_context", "external_information", "formatting_requirements", "topic"],
        template=template
    )
    
    final_prompt = prompt.format(
        system_role=system_role,
        audience=audience,
        tone=tone,
        previous_context=previous_context or "None",
        external_information=external_information or "None",
        formatting_requirements=formatting_requirements or "Bullet",
        topic=topic
    )
    
    print("\n Generated Prompt:", final_prompt)
    response = llm.invoke(final_prompt)
    print("\n Gemini Response:", response.content)
     
     
def main():
    print("\n -- Context Engineering Prompt --")

    while True:
        try:
            output=contextEngg_prompt()
            print(output)

        except Exception as e:
            print(f"Error:{e}\n") 
               
if __name__ == "__main__":
    main()