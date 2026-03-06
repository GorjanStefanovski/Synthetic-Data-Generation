import json
import random
import os
import time
from openai import OpenAI
from typing import List
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY")
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY,
)


#
def call_llm(prompt: str, system_prompt: str = "", model_name: str = "arcee-ai/trinity-large-preview:free") -> str:
    """
    Calls an LLM via the OpenRouter API.
    """
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
            temperature=0.2,
            max_tokens=1500
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"\n[!] Error calling OpenRouter: {e}")
        return "FAIL"


def generate_base_text(facts_triples: List[str], perfect_seeds: List[str], topic: str) -> str:
    system_prompt = (
        "You are an expert Macedonian linguist and educational author. "
        "Your task is to write a highly accurate, grammatically perfect educational text in Macedonian. "
        "CRITICAL: Output ONLY the educational text. Do not write 'Еве го текстот' or any introductions/conclusions."
    )

    few_shot_examples = "\n\n".join([f"Example {i + 1}:\n{seed}" for i, seed in enumerate(perfect_seeds)])
    facts_str = "\n".join([f"- {fact}" for fact in facts_triples])

    prompt = f"""
    Here are examples of the tone, style, and grammar required for the Macedonian educational text. 
    Pay attention to the academic but accessible tone:
    {few_shot_examples}

    Now, write a new educational text about "{topic}".
    You MUST ONLY use the following facts. Do not invent outside information.

    FACTS TO INCLUDE:
    {facts_str}

    Output the final text strictly in Macedonian. NO INTRODUCTIONS.
    """

    return call_llm(prompt, system_prompt)


def evolve_text(base_text: str, evolution_type: str) -> str:
    system_prompt = (
        "You are an expert Macedonian curriculum designer. "
        "CRITICAL: Output ONLY the requested Macedonian text. No pleasantries, no markdown blocks, no 'Еве го препишаниот текст'."
    )

    prompts = {
        "deepen": f"Rewrite the following Macedonian text to be suitable for a university-level textbook. Use advanced terminology, but do NOT change the underlying facts.\n\nText:\n{base_text}",

        "simplify": f"Rewrite the following Macedonian text so it can be easily understood by a 10-year-old. Use simple vocabulary and short sentences. Maintain the core facts.\n\nText:\n{base_text}"
    }

    prompt = prompts.get(evolution_type, prompts["deepen"])
    return call_llm(prompt, system_prompt)



def generate_reasoning_and_examples(base_text: str, context_type: str) -> str:
    system_prompt=(
        #obid 2
        "You are an expert educator. Your goal is to explain concepts clearly in Macedonian."
        "CRITICAL: Output ONLY the requested Macedonian text. No pleasantries."
    )

    prompts={
        # --- REASONING (Логика) ---
        "reasoning": f"""
            TASK: Explain the logic behind the following fact in Macedonian.

            INPUT FACT: "{base_text}"

            INSTRUCTIONS:
            1. Start directly with the explanation. Do not say "Here is the explanation".
            2. Use words like "Ова се случува бидејќи...", "Причината за ова е...", "Следствено...".
            3. Keep it academic but clear for a student.
            4. Focus on CAUSE -> EFFECT.

            OUTPUT (Macedonian only):
            """,

        # --- SCENARIO (Пример) ---
        "scenario": f"""
            TASK: Create a concrete real-world example based on the following fact in Macedonian.

            INPUT FACT: "{base_text}"

            INSTRUCTIONS:
            1. Start directly with the scenario.
            2. Use a specific setting (e.g., "Замислете дека возите велосипед...", "Кога ставате шеќер во чај...").
            3. Connect the scenario back to the fact.
            4. Make it relatable for a 13-15 year old student.

            OUTPUT (Macedonian only):
            """
    }

    selected_prompt = prompts.get(context_type, prompts["reasoning"])
    return call_llm(selected_prompt, system_prompt)



def filter_for_reasoning(text:str,context_type:str="general")->bool:
    """
        Evaluates quality based on the type of content (reasoning vs scenario).
        """
    system_prompt = "You are a quality control bot for a Macedonian educational dataset. Reply ONLY with PASS or FAIL."

    # Специфични правила за секој тип
    if context_type == "reasoning":
        criteria = "1. Must explain WHY/HOW (logic). 2. Must be formal Macedonian. 3. No Serbian, Bulgarian just Macedonian words."
    elif context_type == "scenario":
        criteria = "1. Must be a concrete example/story. 2. Must not be just a definition. 3. Proper Macedonian."
    else:
        criteria = "1. Must be grammatically correct Macedonian. 2. No hallucinations."

    prompt = f"""
        Evaluate this text against the criteria below.

        TEXT: "{text}"
    
        CRITERIA:
        {criteria}

        If it meets the criteria, reply 'PASS'.
        If it fails (bad language, wrong logic, or wrong format), reply 'FAIL'.
        """


    judgment = call_llm(prompt, system_prompt, model_name="arcee-ai/trinity-large-preview:free").strip()
    return "PASS" in judgment.upper()



def filter_generation(text: str) -> bool:
    """
    Acts as the 'Critic'. Now uses Chain-of-Thought to avoid falsely failing good texts.
    """
    system_prompt = "You are an evaluator for the Macedonian language."

    prompt = f"""
    Evaluate the following text for use in a Macedonian school textbook.

    Text to evaluate:
    {text}

    Check for:
    1. Serbian/Bulgarian loanwords (e.g., 'tačno', 'obavezno').
    2. Severe grammatical errors.
    3. LLM boilerplate (e.g., "Еве го текстот").

    First, write 1 short sentence analyzing the text quality.
    Then, on a new line, write exactly 'STATUS: PASS' if it is acceptable, or 'STATUS: FAIL' if it violates the rules above.
    """

    judgment = call_llm(prompt, system_prompt, model_name="arcee-ai/trinity-large-preview:free").strip()

    print(f"   [Critic]: {judgment.split('STATUS:')[0].strip()}")

    return "STATUS: PASS" in judgment.upper()


def load_golden_seeds_from_jsonl(file_paths: List[str], num_seeds: int = 3) -> List[str]:
    all_texts = []
    for path in file_paths:
        if not os.path.exists(path):
            continue

        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip(): continue
                try:
                    record = json.loads(line)
                    text = record.get("text", "").strip()
                    word_count = len(text.split())
                    if 40 < word_count < 150:
                        all_texts.append(text)
                except json.JSONDecodeError:
                    continue

    if not all_texts:
        raise ValueError("Could not find suitable text in the provided JSONL files.")

    return random.sample(all_texts, min(num_seeds, len(all_texts)))


def get_random_record_for_augmentation(file_paths: List[str]) -> str:
    seeds = load_golden_seeds_from_jsonl(file_paths, num_seeds=50)
    return random.choice(seeds)


def run_gap_filling_pipeline(missing_topic: dict, jsonl_files: List[str]):
    print(f"\n--- SCENARIO 1: Filling Missing Data for '{missing_topic['topic']}' ---")
    perfect_seeds = load_golden_seeds_from_jsonl(jsonl_files, num_seeds=2)

    print("1. Generating base text...")
    base_text = generate_base_text(missing_topic['facts'], perfect_seeds, missing_topic['topic'])

    if not filter_generation(base_text):
        print("-> [!] Base text failed quality filter. Discarding.")
        return []

    print("-> Base text passed quality checks!")
    return [{"role": "base", "text": base_text}]


def run_augmentation_pipeline(jsonl_files: List[str]):
    print(f"\n--- SCENARIO 2: Augmenting Sparse Data ---")
    original_text = get_random_record_for_augmentation(jsonl_files)
    print(f"Original Text snippet: {original_text[:80]}...\n")

    generated_dataset = [{"role": "original", "text": original_text}]

    print("2. Evolving the original text into different complexities...")
    for evo_type in ["deepen", "simplify"]:
        evolved_text = evolve_text(original_text, evo_type)

        if filter_generation(evolved_text):
            generated_dataset.append({"role": evo_type, "text": evolved_text})
            print(f"-> Successfully generated '{evo_type}' variation.")
        else:
            print(f"-> [!] '{evo_type}' variation failed quality filter.")

    return generated_dataset


def run_augmentation_pipeline_second(jsonl_files: List[str]):
    print(f"\n--- SCENARIO: Generating Advanced Context (Reasoning & Scenarios) ---")
    original_text = get_random_record_for_augmentation(jsonl_files)
    print(f"Original Text snippet: {original_text[:100]}...\n")

    generated_dataset = [{"role": "original", "text": original_text}]

    new_types = ["reasoning", "scenario"]

    print("2. Generating advanced context...")

    for ctx_type in new_types:
        new_content = generate_reasoning_and_examples(original_text, ctx_type)
        if filter_for_reasoning(new_content):
            generated_dataset.append({"role": ctx_type, "text": new_content})
            print(f"-> Successfully generated '{ctx_type}' context.")
        else:
            print(f"-> [!] '{ctx_type}' failed quality filter.")

    return generated_dataset



def generate_questions_from_text(base_text: str,num_questions: int=2)->list:
    """
        Generates a list of questions based on the provided text using GPT-4o-mini.
        Returns a Python list of strings.
    """
    system_prompt = (
        "You are an expert educator for Macedonian middle schools (grades 7-8). "
        "Your task is to generate questions based strictly on the provided text. "
        "CRITICAL: Output ONLY a valid JSON array of strings containing the questions in Macedonian. No markdown, no pleasantries."
    )

    prompt = f"""
        Read the following text and generate exactly {num_questions} different questions based ONLY on its content.
        - Make one question factual (What/Who/Where).
        - Make one question conceptual or logical (Why/How).

        TEXT:
        "{base_text}"

        OUTPUT FORMAT (Strictly JSON):
        ["Прашање 1", "Прашање 2"]
        """

    # Користиме gpt-4o-mini бидејќи е одличен за следење инструкции и JSON формат
    response_text = call_llm(prompt, system_prompt, model_name="openai/gpt-4o-mini")

    # Чистење на одговорот во случај моделот да врати markdown блокови (```json ... ```)
    clean_response = response_text.strip().strip('```json').strip('```').strip()

    try:
        questions=json.loads(clean_response)
        if isinstance(questions,list):
            return questions
        else:
            return []
    except json.JSONDecodeError:
        print(f"   [!] Error parsing JSON from LLM: {clean_response}")
        return []



def first_judge_question_relevance(base_text: str, question: str) -> dict:
    """
        Acts as Judge 1. Evaluates if the generated question is relevant,
        answerable from the text, and grammatically correct.
        Uses a DIFFERENT model to avoid self-preference bias.
    """
    system_prompt = (
        "You are an impartial, strict evaluator for Macedonian educational materials. "
        "Your job is to catch logical fallacies, bad grammar, or questions that cannot be answered by the text. "
        "CRITICAL: Output ONLY a valid JSON object. No markdown, no pleasantries."
    )

    prompt = f"""
        Evaluate the following QUESTION based on the provided TEXT.

        TEXT: "{base_text}"
        QUESTION: "{question}"

        CRITERIA FOR APPROVAL:
        1. Relevance: Is the question directly answerable using ONLY the provided text? (If it requires outside knowledge, it fails).
        2. Language: Is it written in standard, grammatically correct Macedonian? (No Serbian/Bulgarian loanwords).
        3. Clarity: Does the question make sense for a 7th/8th-grade student?
        4. Non-Trivial: Is the question too obvious or a simple copy-paste of the text? (If it requires ZERO thinking from the student, it MUST FAIL).
        5. Format: If the question starts with "Што мислите..." or "Дали знаете...", it MUST FAIL. It must be a direct educational question.

        Return a JSON object with two keys:
        - "is_approved": true if it meets ALL criteria, false otherwise.
        - "reason": A short 1-sentence explanation in Macedonian of why you approved or rejected it.

        OUTPUT FORMAT (Strictly JSON):
        {{"is_approved": true, "reason": "Текстот јасно го содржи одговорот на ова прашање и е граматички точно."}}
        """

    # Користиме различен модел за објективна проценка
    response_text=call_llm(prompt,system_prompt,model_name="meta-llama/llama-3.3-70b-instruct")

    # Чистење на излезот од евентуални markdown блокови
    clean_response = response_text.strip().strip('```json').strip('```').strip()

    try:
        result=json.loads(clean_response)

        if "is_approved" in result and "reason" in result:
            return result
        else:
            return {"is_approved": False, "reason": "Судијата не врати правилен JSON формат."}
    except json.JSONDecodeError:
        print(f"   [!] Error parsing JSON from Judge 1: {clean_response}")
        return {"is_approved": False, "reason": "Грешка при парсирање на одговорот од судијата."}



def generate_answer(question: str) -> str:
    """
        Generates an answer to the approved question using the model's internal knowledge.
        Tailored for 7th/8th-grade students in Macedonia.
    """
    system_prompt = (
        "You are an expert teacher in Macedonia for middle school students (grades 7 and 8). "
        "Your task is to provide clear, accurate, and easy-to-understand answers to student questions. "
        "CRITICAL: Output ONLY the answer in Macedonian. No pleasantries, no 'Еве го одговорот'."
    )

    prompt = f"""
        Please answer the following educational question. 

        RULES:
        1. Ensure the explanation is factually correct but accessible to a 13-14 year old student.
        2. Do not use overly complex academic jargon unless you explain it.
        3. Use standard Macedonian language (no Serbian/Bulgarian loanwords).

        QUESTION:
        "{question}"

        OUTPUT: Write the answer directly.
        """

    # Го користиме нашиот креатор (GPT) со малку повисока температура за природен говор
    response_text=call_llm(prompt,system_prompt,model_name="openai/gpt-4o-mini")

    return response_text.strip()



def second_judge_answer_correctness(question:str, answer: str) -> dict:
    """
        Acts as Judge 2. Evaluates if the generated answer correctly,
        accurately, and appropriately answers the question.
        Uses an independent model.
    """

    system_prompt = (
        "You are an impartial, strict educational evaluator in Macedonia. "
        "Your job is to verify that answers to questions are factually correct, "
        "age-appropriate (grades 7-8), and written in standard Macedonian. "
        "CRITICAL: Output ONLY a valid JSON object. No markdown blocks."
    )

    prompt = f"""
        Evaluate the following ANSWER to the given QUESTION.

        QUESTION: "{question}"
        ANSWER: "{answer}"

        CRITERIA FOR APPROVAL:
        1. Factual Accuracy: Is the answer factually correct in the real world? (Hallucinations fail).
        2. Relevance: Does it directly answer the specific question asked?
        3. Complexity: Is it suitable for a 13-14 year old student? (Not too academic, not too childish).
        4. Language: Is it written in standard, grammatically correct Macedonian? (No Serbian/Bulgarian loanwords).
        5. Natural Tone: Does the answer sound like a robotic AI? (If it uses overly robotic phrases, it MUST FAIL).
        6. Completeness: Does the answer actually explain the 'Why/How', or does it just state a fact without context? If it lacks explanation, it MUST FAIL.

        Return a JSON object with two keys:
        - "is_approved": true if it meets ALL criteria perfectly, false otherwise.
        - "reason": A short 1-sentence explanation in Macedonian of why you approved or rejected it.

        OUTPUT FORMAT (Strictly JSON):
        {{"is_approved": true, "reason": "Одговорот е точен, директен и користи соодветен речник за возраста."}}
        """

    # Повторно користиме независен модел за да избегнеме пристрасност
    response_text=call_llm(prompt,system_prompt,model_name="meta-llama/llama-3.3-70b-instruct")

    # Чистење од markdown (на пр. ```json ... ```)
    clean_response = response_text.strip().strip('```json').strip('```').strip()

    try:
        result=json.loads(clean_response)
        if "is_approved" in result and "reason" in result:
            return result
        else:
            return {"is_approved": False, "reason": "Судија 2 не врати правилен JSON формат."}
    except json.JSONDecodeError:
        print(f"   [!] Error parsing JSON from Judge 2: {clean_response}")
        return {"is_approved": False, "reason": "Грешка при парсирање на одговорот од Судија 2."}



def run_qa_pipeline(original_text: str) -> list:
    """
        Го извршува целосниот циклус: Текст -> Прашања -> Судија 1 -> Одговор -> Судија 2.
        Враќа листа од валидни QA (Question-Answer) речници спремни за зачувување во JSONL.
    """

    approved_qa_pairs=[]
    print("\n--- Стартување на QA Pipeline ---")
    print(f"Контекст: {original_text[:80]}...")

    questions=generate_questions_from_text(original_text,num_questions=2)

    if not questions:
        print("   [!] Не се генерираа валидни прашања. Го прескокнуваме овој текст.")
        return []

    for idx,q in enumerate(questions):
        print(f"\n   -> Проверка на Прашање {idx + 1}: {q}")

        judge1_result=first_judge_question_relevance(original_text,q)

        if not judge1_result.get("is_approved"):
            print(f"      [X] Отфрлено од Судија 1: {judge1_result.get('reason')}")
            continue

        print("      [✓] Одобрено од Судија 1. Генерирам одговор...")

        answer=generate_answer(q)

        if not answer or answer=="FAIL":
            print("      [!] Грешка при генерирање одговор.")
            continue

        print(f"      Одговор: {answer[:60]}...")

        judge2_result=second_judge_answer_correctness(q,answer)

        if not judge2_result.get("is_approved"):
            print(f"      [X] Отфрлено од Судија 2: {judge2_result.get('reason')}")
            continue

        print("      [✓] Одобрено од Судија 2! Успешно спакувано.")

        #Ако стигне до тука значи дека и прашањето и одговорот биле одобрени значи дека може да се направи question and answer pair
        qa_pair={
            "context":original_text,
            "question":q,
            "answer":answer,
            "judge1_reasoning":judge1_result.get("reason",""),
            "judge2_reasoning":judge2_result.get("reason","")
        }

        approved_qa_pairs.append(qa_pair)


    return approved_qa_pairs


# EXECUTION
if __name__ == "__main__":
    my_golden_datasets = [
        "fizika_7mo_standardized_dataset.jsonl",
        "geografija_7_standardized_dataset.jsonl",
        "gragansko_8_standardized_dataset.jsonl",
        "hemija_7_standardized_dataset.jsonl",
        "makedonski_jazik_7mo_standardized_dataset.jsonl",  # Ја тргнавме дуплата .jsonl екстензија
        "muzicko_8mo_standardized_dataset.jsonl"
    ]

    TARGET_EXAMPLES = 150  # Стави помала бројка за првиот тест
    generated_count = 0
    output_filename = "synthetic_qa_dataset_v3.jsonl"

    with open(output_filename, "w", encoding="utf-8") as outfile:
        while generated_count < TARGET_EXAMPLES:
            print(f"\n======================================")
            print(f"Вкупно генерирани: {generated_count}/{TARGET_EXAMPLES}")

            try:
                # 1. Земаме по случаен избор еден текст податоците
                original_text = get_random_record_for_augmentation(my_golden_datasets)

                # 2. Го пуштаме низ новиот QA Pipeline
                qa_results = run_qa_pipeline(original_text)

            except Exception as e:
                print(f"[!] Критична грешка во pipeline-от: {e}. Обид повторно...")
                time.sleep(2)
                continue


            for item in qa_results:
                json.dump(item, outfile, ensure_ascii=False)
                outfile.write("\n")
                outfile.flush()

                generated_count += 1
                if generated_count >= TARGET_EXAMPLES:
                    break


            time.sleep(1)

    print(f"\nГотово! Успешно генерирани {generated_count} QA примери.")
    print(f"Податоците се зачувани во: {output_filename}")
