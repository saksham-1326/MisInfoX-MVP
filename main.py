# MAIN CONTROLLER
CLASS MultimodalIntegrityEngine:
    
    # Initialize Models (Singleton Pattern)
    INIT:
        Load roberta_model FROM "finetuned-fake-news-roberta"  # [cite: 59]
        Load clip_model FROM "openai/clip-vit-base-patch32"    # [cite: 77]
        Load llm_agent FROM "gpt-4-turbo"                      # [cite: 62]
        Load explainer FROM "lime_text_explainer"              # [cite: 126]
        
    FUNCTION Analyze_Content(user_text, image_url, page_url):
        
        # --- PHASE 1: PARALLEL ANALYSIS ---
        
        # 1. Textual Probability (Is the language suspicious?)
        text_prob_fake = Analyze_Text_Style(user_text)
        
        # 2. Multimodal Consistency (Does the image match the text?)
        # Detects "Cheap Fakes" (out-of-context images) [cite: 28]
        visual_consistency_score = Analyze_Image_Context(user_text, image_url)
        
        # 3. Agentic Verification (Is the factual claim true?)
        # Uses external search tools to find evidence [cite: 67]
        fact_check_result = Verify_Claims_Agent(user_text)
        
        # 4. Deepfake Detection (External API)
        # Checks for facial manipulation artifacts [cite: 179]
        deepfake_score = Call_Sightengine_API(image_url)

        # --- PHASE 2: EXPLAINABILITY (XAI) ---
        
        # Generate Heatmap for UI (Why is it fake?)
        # Green words = Credible, Red words = Suspicious [cite: 127]
        explanation_heatmap = Generate_LIME_Explanation(user_text, roberta_model)

        # --- PHASE 3: AGGREGATION & SCORING ---
        
        final_trust_score = Calculate_Weighted_Score(
            text_prob_fake, 
            visual_consistency_score, 
            fact_check_result.verdict,
            deepfake_score
        )
        
        RETURN {
            "score": final_trust_score,         # 0-100 Trust Score
            "label": Determine_Label(final_trust_score), # "Verified", "Warning", "Fake"
            "explanation": explanation_heatmap, # Visual data for UI
            "evidence": fact_check_result.sources # Links to real articles
        }

# ---------------------------------------------------------
# SUB-MODULES (Detailed Logic)
# ---------------------------------------------------------

FUNCTION Analyze_Text_Style(text):
    # Uses RoBERTa (Transformer) instead of simple TF-IDF [cite: 59]
    tokens = Tokenize(text)
    embeddings = roberta_model.encode(tokens)
    prediction = roberta_model.predict(embeddings)
    RETURN prediction.probability_of_fake

FUNCTION Analyze_Image_Context(text, image):
    # Uses CLIP Zero-Shot Classification [cite: 79]
    image_vector = clip_model.encode_image(image)   # [cite: 81]
    text_vector = clip_model.encode_text(text)      # [cite: 82]
    
    # Calculate Cosine Similarity
    similarity = Cosine_Similarity(image_vector, text_vector) # [cite: 83]
    
    IF similarity < THRESHOLD (e.g., 0.2):
        RETURN "High_Risk_Out_Of_Context"
    ELSE:
        RETURN "Consistent"

FUNCTION Verify_Claims_Agent(text):
    # Agentic Workflow: Parsing -> Retrieval -> Verification [cite: 65]
    
    # Step 1: Extract Factual Claims
    claims = llm_agent.prompt("Extract distinct factual claims from: " + text) # [cite: 66]
    
    evidence_list = []
    
    FOR claim IN claims:
        # Step 2: Retrieve Evidence
        # Uses Google Fact Check Tools API [cite: 67]
        search_results = GoogleFactCheckAPI.search(claim)
        
        # Step 3: Verify Consistency
        verdict = llm_agent.prompt(
            "Does this evidence support the claim? Claim: " + claim + 
            " Evidence: " + search_results
        ) # [cite: 68]
        
        evidence_list.append({claim, verdict, search_results.url})
        
    RETURN Aggregate_Verdicts(evidence_list) # [cite: 69]

FUNCTION Generate_LIME_Explanation(text, model):
    # Local Interpretable Model-agnostic Explanations [cite: 122]
    
    # Perturbs input (removes words) to see which change prediction [cite: 123]
    explainer = LimeTextExplainer()
    exp = explainer.explain_instance(text, model.predict_proba)
    
    # Returns list of (word, contribution_weight)
    RETURN exp.as_list()
