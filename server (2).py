# --- 1. Import Libraries ---
import os
from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline, set_seed, AutoTokenizer, AutoModelForCausalLM
import torch
import logging

# --- 2. Initialize the App and AI Model ---

# Set a basic configuration for the logger
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)
CORS(app) # Allow your chatbot.html to make requests

# Define the model to use
model_name = "ibm-granite/granite-4.0-h-micro"
pipe = None # We'll load the model in a moment

try:
    logging.info(f"Loading Hugging Face model: {model_name}...")
    
    # Check if a GPU is available and use it
    device_map = "cuda" if torch.cuda.is_available() else "cpu"
    
    # --- NEW: Load the model with 4-bit quantization for speed ---
    # This uses the 'bitsandbytes' library (you may need to install it: pip install bitsandbytes)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        torch_dtype=torch.bfloat16, 
        load_in_4bit=True  # Load in 4-bit
    )
    
    # --- NEW: Load the tokenizer separately ---
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # --- NEW: Create pipeline from the loaded 4-bit model and tokenizer ---
    pipe = pipeline(
        "text-generation", 
        model=model,
        tokenizer=tokenizer
    )
    
    logging.info("Model loaded successfully!")
    
except Exception as e:
    logging.error(f"Error loading model: {e}")

# --- 3. Define the API Route ---
@app.route('/ask', methods=['POST'])
def ask_bot():
    global pipe
    
    if pipe is None:
        logging.error("Pipeline is not initialized.")
        return jsonify({"error": "AI model is not ready."}), 500

    data = request.json
    if not data or 'prompt' not in data:
        return jsonify({"error": "No prompt provided."}), 400
        
    user_prompt = data['prompt']
    logging.info(f"Received prompt: '{user_prompt}'")
    
    try:
        # Format the prompt for the model
        formatted_prompt = f"Question: {user_prompt}\nAnswer:"
        
        response = pipe(
            formatted_prompt, 
            max_new_tokens=150,
            num_return_sequences=1,
            eos_token_id=pipe.tokenizer.eos_token_id
        )
        
        bot_response = response[0]["generated_text"]
        
        # Clean the response to get only the answer
        if formatted_prompt in bot_response:
             answer_only = bot_response.split(formatted_prompt)[-1].strip()
        else:
             answer_only = bot_response.strip()

        if not answer_only:
            answer_only = "I'm not sure how to respond to that."
            
        logging.info(f"Generated answer: '{answer_only}'")
        
        # Send the clean answer back to the HTML
        return jsonify({"answer": answer_only})

    except Exception as e:
        logging.error(f"Error during model inference: {e}")
        return jsonify({"error": f"Error generating response: {e}"}), 500

# --- 4. Run the Server ---
if __name__ == '__main__':
    # Makes the server run when you execute 'python server.py'
    logging.info("Starting FinBot backend server on http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=False) 