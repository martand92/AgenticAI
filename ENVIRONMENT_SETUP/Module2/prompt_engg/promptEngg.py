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

#Basic prompt template
def single_prompt_demo():
    print("\n -- Prompt Template --")

    #Ask for template constraints
    topic = input("Enter a topic for the prompt: ").strip()
    tone = input("Enter a tone for the prompt: ").strip()
    length = input("Choose length (short/medium/long): ").strip()

    #Design template text
    template_text = (
        "Write a {tone} explanation about the topic: {topic}."
        "Make the explanation {length} and easy to understand."
    )

    #Create template with contraints and text
    prompt = PromptTemplate(
        input_variables=["tone", "topic", "length"], 
        template=template_text
    )

    final_prompt = prompt.format(tone=tone, topic=topic, length=length)
    print("\n Generated Prompt:")
    print(final_prompt)

    print("\n -- Sending to Gemini --")
    response = llm.invoke(final_prompt)
    
    print("\n Gemini Response:")
    print(response.content)


#Additional prompt template enforcing role and behavior within interation
def chat_prompt_demo():
    print("\n -- Chat Prompt Template --")

    system_role = input("Enter the system role (e.g., 'You are a tutor.'): ").strip()
    user_question = input("Enter the user's question: ").strip()
    tone = input("Enter the desired tone for the response: friendly/strict/expert:").strip()

    #Chat template with structured message roles
    chat_template = ChatPromptTemplate.from_messages([
        ("system", "{system_role}\nPlease respond in a {tone} tone."),
        ("user", "{user_question}"),
    ])

    #Format the chat messages
    formatted_chat = chat_template.format_messages(
        system_role=system_role, 
        user_question=user_question, 
        tone=tone
    )

    print("\n Generated Chat Prompt:")
    for msg in formatted_chat:
        print(f"{msg.type.upper()}: {msg.content}")

    print("\n -- Sending to Gemini --")
    response = llm.invoke(formatted_chat)

    print("\n Gemini Response:")
    print(response.content)


def main():
    print("Gemini Prompt Engineering (LangChain Integration) \n")

    print("Choose a prompt template demo:")
    print("1. Single Prompt Template")
    print("2. Chat Prompt Template")

    choice = input("Enter your choice (1 or 2): ").strip()
    if choice == "1":
        single_prompt_demo()
    elif choice == "2":
        chat_prompt_demo()
    else:
        print("Invalid choice. Please enter 1 or 2.")

if __name__ == "__main__":
    main();