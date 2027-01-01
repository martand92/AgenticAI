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
def zero_shot_prompt():
    print("\n -- Zero Shot Prompt --")

    #Ask for template constraints
    topic = input("Enter a topic for the prompt: ").strip()
    

    #Design template text
    template_text = (
        "Explain the topic: {topic} in simple language"
    )

    #Create template with contraints and text
    prompt = PromptTemplate(
        input_variables=["topic"], 
        template=template_text
    )

    final_prompt = prompt.format(topic=topic)
    print("\n Generated Prompt:", final_prompt)
    response = llm.invoke(final_prompt)
    print("\n Gemini Response:", response.content)


#Few-Shot Prompting
def few_shot_prompt():
    print("\n -- Few Shot Prompt --")

    topic = input("Enter a topic:").strip()
    template="""
    Provide clear and concise explanations for the following topic following same tone, structure and depth as scientific explanations
    Topic: {topic}
    Explanation:
    """

    

    final_prompt = PromptTemplate(
        input_variables=["topic"], 
        template=template
    ).format(topic=topic)

    print("\n Generated Prompt:", final_prompt)
    response = llm.invoke(final_prompt)
    print("\n Gemini Response:", response.content)

#Chain of though Prompting
def chain_of_thought_prompt():
    print("\n -- Chain of Thought Prompt --")

    topic = input("Enter a topic").strip()
    
    #Step 1 : Generate a brief explanation of the topic
    step1_prompt=PromptTemplate(
        input_variables=["topic"],
        template="Provide a brief explanation of the topic: {topic}"
    ).format(topic=topic)
    step1_response = llm.invoke(step1_prompt)
    print("\n Step 1 - Output:", step1_response.content)
    
    
    #Step 2 : Expand using analogies
    step2_prompt=PromptTemplate(
        input_variables=["topic", "step1_output"],
        template="Expand on the topic: {topic} using analogies and examples. Use the following explanation as a reference: {step1_output}"
    ).format(topic=topic, step1_output=step1_response.content)
    step2_response = llm.invoke(step2_prompt)
    print("\n Step 2 - Output:", step2_response.content)
    
#High Quality Prompting
def high_quality_prompt():
    print("\n -- High Quality Prompt --")
    topic = input("Enter a topic").strip()
    audience = input("Enter the target audience (e.g., students, professionals): ").strip()
    tone = input("Enter the desired tone (e.g., formal, friendly, expert): ").strip()
    
    template = """
    you are an expert instructor.
    Audience: {audience}
    Tone: {tone}
    Explain the topic: {topic} in a clear and concise manner, providing examples and analogies where appropriate.
    """
    
    final_prompt = PromptTemplate(
        input_variables=["topic", "audience", "tone"],
        template=template
    ).format(topic=topic, audience=audience, tone=tone)
    
    
    print("\n Generated Prompt:", final_prompt)
    response = llm.invoke(final_prompt)
    print("\n Gemini Response:", response.content)
        
        
        
#Chat Oriented Prompting
def chat_oriented_prompt():
    print("\n -- Chat Oriented Prompt --")
    system_role = input("Enter the system role (e.g., 'You are a tutor.'): ").strip()
    user_question = input("Enter the user's question: ").strip()
    tone = input("Enter the desired tone for the response: friendly/strict/expert:").strip()
    chat_template = ChatPromptTemplate.from_messages([
        ("system", "{system_role}\nPlease respond in a {tone} tone."),
        ("user", "{user_question}"),
    ])
    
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
    print("\n Gemini Response:", response.content)
            
        
def main():
    print("Gemini Prompt Engineering (LangChain Integration) \n")
    print("Choose a prompt template demo:")
    print("1. Zero Shot Prompt")
    print("2. Few Shot Prompt")
    print("3. Chain of Thought Prompt")
    print("4. High Quality Prompt")
    print("5. Chat Oriented Prompt")
    choice = input("Enter your choice (1-5): ").strip()
    if choice == "1":
        zero_shot_prompt()
    elif choice == "2":
        few_shot_prompt()
    elif choice == "3":
        chain_of_thought_prompt()
    elif choice == "4":
        high_quality_prompt()
    elif choice == "5":
        chat_oriented_prompt()
    else:
        print("Invalid choice. Please enter a number between 1 and 5.")
        
if __name__ == "__main__":
    main()