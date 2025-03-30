from typing import List
from sentence_transformers import SentenceTransformer, util
import numpy as np
import litellm
import colorama
from loguru import logger
import argparse
import sys

class PromptPerturbationSaliency:
    def __init__(self,
                 embedding_model: str = 'all-MiniLM-L6-v2',
                 inference_model: str = 'openai/gpt-4o',
                 api_base: str = None
                 ):
        """
        Initialize the saliency calculator with a SentenceBERT model.
        
        :param embedding_model: Name of the SentenceBERT model to use
        :param inference_model: Name of the inference model to use
        :param api_base: API base URL
        """
        self._embedding_model = SentenceTransformer(embedding_model, trust_remote_code=True)
        self._inference_model = inference_model
        self._api_base = api_base
    
    def calculate_token_saliency(self, 
                                  prompt: str, 
                                  mask_token: str = '[MASK]') -> List[float]:
        """
        Calculate saliency scores for each token in the prompt by masking.
        
        :param prompt: Original input prompt
        :param mask_token: Token used for masking
        :return: List of saliency scores for each token
        """
        # Tokenize the prompt
        tokens = prompt.split()
        
        # Baseline output embedding
        base_output_emb = self._get_output_embedding(prompt)
        
        # Calculate saliency for each token
        saliency_scores = []
        for j in range(len(tokens)):
            # Create perturbed prompt by masking the jth token
            perturbed_tokens = tokens.copy()
            perturbed_tokens[j] = mask_token
            perturbed_prompt = ' '.join(perturbed_tokens)
            
            # Get output embedding for perturbed prompt
            perturbed_output_emb = self._get_output_embedding(perturbed_prompt)
            
            # Calculate similarity and saliency
            similarity = util.pytorch_cos_sim(base_output_emb, perturbed_output_emb).item()
            saliency_score = 1 - similarity
            saliency_scores.append(saliency_score)
        
        return saliency_scores

    def model_inference(self, prompt):
        """
        Submit the prompt to a model for inference and return the response.
        """
        logger.debug(f"Prompt: {prompt}")
        response = litellm.completion(
            model=self._inference_model,
            api_base=self._api_base,
            messages=[{ "role": "user", "content": prompt }])
        logger.debug(f"Response: {response.choices[0].message.content}")
        return response.choices[0].message.content


    def _get_output_embedding(self, prompt: str) -> np.ndarray:
        """
        Get the embedding for the output.
        
        :param prompt: Input prompt
        :return: Embedding of the output
        """
        
        # Generate output
        output = self.model_inference(prompt)
        
        # Embed the output
        return self._embedding_model.encode(output, convert_to_tensor=True)

def visualize_saliency(prompt: str, saliency_scores: List[float], normalize: bool = False):
    """
    Visualize saliency scores for tokens in a prompt using a color gradient.
    
    Args:
        prompt (str): The original input prompt
        saliency_scores (list): List of saliency scores corresponding to each token
    """
    # Initialize colorama
    colorama.init(autoreset=True)
    
    # Tokenize the prompt (assuming simple whitespace splitting)
    tokens = prompt.split()
    
    # Ensure saliency scores match the number of tokens
    assert len(tokens) == len(saliency_scores), \
        "Number of tokens must match number of saliency scores"
    
    # Create a color gradient from blue (low saliency) to red (high saliency)
    def get_color_for_saliency(score):
        # Clamp score between 0 and 1
        score = max(0, min(1, score))
        
        # Use colorama's Fore (foreground) colors
        if score < 0.2:
            return colorama.Fore.BLUE
        elif score < 0.4:
            return colorama.Fore.CYAN
        elif score < 0.6:
            return colorama.Fore.GREEN
        elif score < 0.8:
            return colorama.Fore.YELLOW
        else:
            return colorama.Fore.RED
    
    if normalize:
        saliency_scores = (saliency_scores-np.min(saliency_scores))/np.max(saliency_scores)

    # Colorize each token based on its saliency score
    colored_tokens = []
    for token, score in zip(tokens, saliency_scores):
        # Get color based on saliency
        color = get_color_for_saliency(score)
        
        # Apply color and bright style
        colored_token = f"{color}{colorama.Style.BRIGHT}{token}{colorama.Style.RESET_ALL}"
        colored_tokens.append(colored_token)
    
    # Combine and print the colored tokens
    colored_prompt = " ".join(colored_tokens)
    print(colored_prompt, "\n")

def show_saliency_scale():
    scores = np.array(range(10))/10
    prompt = " ".join([str(i) for i in scores])
    visualize_saliency(prompt, scores)



# Example usage
def main():
    # Create the argument parser
    parser = argparse.ArgumentParser(description='Perturbation-based black-box prompt saliency visualization')

    # Add positional arguments (required)
    parser.add_argument('prompt', help='Prompt you want to analyze')

    # Add optional arguments
    parser.add_argument('-l', '--log',
                        help='Log level (e.g. DEBUG, INFO, WARNING, ERROR)',
                        default='INFO')

    parser.add_argument('-m', '--model',
                        help='Model to send the prompt to',
                        default='openai/gpt-4o')

    parser.add_argument('-e', '--embedding-model',
                        help='Model to send the prompt to',
                        default='all-MiniLM-L6-v2')

    parser.add_argument('-a', '--api-base',
                        help='API base URL for locally hosted models')

    # Parse the arguments
    args = parser.parse_args()

    # Initialize the saliency calculator
    saliency_calculator = PromptPerturbationSaliency(
        embedding_model=args.embedding_model,
        inference_model=args.model,
        api_base=args.api_base
    )
    
    # Example prompts
    # prompt = "Tell me about the history of artificial intelligence"
    # prompt = "Who was Pythagoras?"
    # prompt = "Who was Pythagoras? Please answer in at most two sentences."
    # prompt = "The opposite of ' small ' is : ( answer with one word )"
    # prompt = "List the capital city and its location of the following countries : China , USA , Canada and Japan ."

    # Example models
    # openai/gpt-4o (default)
    # mistral/open-mistral-nemo (API)
    # ollama/gemma3:latest (local)
    # ollama/phi4:latest
    # ollama/gemma3:27b

    prompt = args.prompt


    logger.remove()
    logger.add(sys.stderr, level=args.log)

    print("\n-= Input prompt =-")
    print(f"{colorama.Fore.WHITE}{colorama.Style.BRIGHT}{prompt}{colorama.Style.RESET_ALL}\n")

    print("-= Inference model =-")
    print("You are testing the prompt against: "
        f"{colorama.Fore.WHITE}{colorama.Style.BRIGHT}{args.model}{colorama.Style.RESET_ALL}\n")

    print("-= Embedding model =-")
    print("You are embedding model responses with: "
        f"{colorama.Fore.WHITE}{colorama.Style.BRIGHT}{args.embedding_model}{colorama.Style.RESET_ALL}\n")

    # Calculate token-wise saliency
    saliency_scores = saliency_calculator.calculate_token_saliency(prompt)

    # Print results
    for token, score in zip(prompt.split(), saliency_scores):
        logger.info(f"Token: {token} => Score: {score:.4f}")

    ### ADD A GRADIENT OF COLORS
    print("\n-= Color scale for saliency scores =-")
    show_saliency_scale()

    # visualize plain saliency scores
    print("-= Saliency visualization =-")
    visualize_saliency(prompt, saliency_scores)

    # visualize normalized saliency scores
    print("-= Saliency visualization (normalized) =-")
    visualize_saliency(prompt, saliency_scores, normalize=True)

if __name__ == "__main__":
    main()