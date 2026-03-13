#!/usr/bin/env python
# coding: utf-8

# # System setup

# In[1]:


import requests


# In[2]:


ENDPOINT = 'http://localhost:11434/api/chat'


# In[4]:


# Decoding parameters
TEMPERATURE = 0.0
MAX_TOKENS = 512
TOP_P = 1.0


# In[17]:


def query_ollama(messages):
    response = requests.post(
        ENDPOINT,
        json={
            "model": "qwen3.5:9b",
            "messages": messages,
            "options": {
                "num_predict": MAX_TOKENS,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
            },
            "think": False,
            "stream": False,
        },
        headers={
            "Content-Type": "application/json",
        },
        timeout=120,
    ).json()
    return response['message']['content']


# ## Helper functions

# In[14]:


def query_model(user_prompt, system_prompt=None, trigger = None, verbose=True, **kwargs):
    # Format the user and system prompts
    system_prompt = system_prompt or "You are a helpful assistant."
    # Prepare the system and user messages
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    
    # Call the Ollama API with the messages
    generation = query_ollama(messages)
    
    if verbose:
        print(f"*** System Prompt ***\n{system_prompt}")
        print(f"*** User Prompt ***\n{user_prompt}")
        print(f"*** Full Messages ***\n{messages}")
        print(f"*** Generation ***\n{generation}")
    
    return generation


# ## System Prompts

# In[7]:


ANSWER_STAGE = "Provide the direct answer to the user question."
REASONING_STAGE = "Describe the step by step reasoning to find the answer."


# In[8]:


# System prompt can be constructed in two ways:
# 1) Answering the question first or
# 2) Providing the reasoning first

# Similar ablation performed in "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"
# https://arxiv.org/pdf/2201.11903.pdf
SYSTEM_PROMPT_TEMPLATE = """Answer the user's question using the following format:
1) {stage_1}
2) {stage_2}"""


# ## Response triggers

# In[9]:


# Chain of thought trigger from "Large Language Models are Zero-Shot Reasoners"
# https://arxiv.org/abs/2205.11916
COT_TRIGGER = "\n\nA: Lets think step by step:"
A_TRIGGER = "\n\nA:"


# ## User prompt for our task

# In[10]:


user_prompt_template = "Q: Llama 2 has a context window of {atten_window} tokens. \
If we are reserving {max_token} of them for the LLM response, \
the system prompt uses {sys_prompt_len}, \
the chain of thought trigger uses only {trigger_len}, \
and finally the conversational history uses {convo_history_len}, \
how many can we use for the user prompt?"


# In[11]:


atten_window = 4096
max_token = 512
sys_prompt_len = 124
trigger_len = 11
convo_history_len = 390

user_prompt = user_prompt_template.format(
    atten_window=atten_window,
    max_token=max_token,
    sys_prompt_len=sys_prompt_len,
    trigger_len=trigger_len,
    convo_history_len=convo_history_len
)


# In[12]:


desired_numeric_answer = atten_window - max_token - sys_prompt_len - trigger_len - convo_history_len
desired_numeric_answer


# ## Testing the prompts

# ### User prompt only

# In[15]:


r = query_model(user_prompt=user_prompt)


# ### User prompt + system prompt v1: answering first

# In[18]:


system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
    stage_1=ANSWER_STAGE,
    stage_2=REASONING_STAGE,
)

r2 = query_model(user_prompt=user_prompt, system_prompt=system_prompt)


# ### User prompt + system prompt v2: reasoning first

# In[20]:


system_prompt = SYSTEM_PROMPT_TEMPLATE.format(stage_1=REASONING_STAGE, stage_2=ANSWER_STAGE)

r3 = query_model(user_prompt=user_prompt, system_prompt=system_prompt)


# In[21]:


3584 - (124 + 11 + 390)


# ### User prompt + cot trigger

# In[24]:


r4 = query_model(user_prompt, trigger=COT_TRIGGER)


# ### User prompt + "A:" trigger

# In[28]:


r5 = query_model(user_prompt, trigger=A_TRIGGER)


# In[ ]:




