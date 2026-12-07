"""Exact prompt templates extracted from the locally used A-Mem evaluator."""
import random

def keyword_prompt(question):
    prompt = f"""Given the following question, generate several keywords, using 'cosmos' as the separator.\n\n                Question: {question}\n\n                Format your response as a JSON object with a "keywords" field containing the selected text. \n\n                Example response format:\n                {{"keywords": "keyword1, keyword2, keyword3"}}"""
    return prompt

def answer_prompt(question, category, answer, context, rng, temperature_c5):
    assert category in [1, 2, 3, 4, 5]
    user_prompt = f'Context:\n                {context}\n\n                Question: {question}\n\n                Answer the question based only on the information provided in the context above.'
    temperature = 0.7
    if category == 5:
        answer_tmp = list()
        if (rng or random).random() < 0.5:
            answer_tmp.append('Not mentioned in the conversation')
            answer_tmp.append(answer)
        else:
            answer_tmp.append(answer)
            answer_tmp.append('Not mentioned in the conversation')
        user_prompt = f'\n                            Based on the context: {context}, answer the following question. {question} \n                            \n                            Select the correct answer: {answer_tmp[0]} or {answer_tmp[1]}  Short answer:\n                            '
        temperature = temperature_c5
    elif category == 2:
        user_prompt = f'\n                            Based on the context: {context}, answer the following question. Use DATE of CONVERSATION to answer with an approximate date.\n                            Please generate the shortest possible answer, using words from the conversation where possible, and avoid using any subjects.   \n\n                            Question: {question} Short answer:\n                            '
    elif category == 3:
        user_prompt = f'\n                            Based on the context: {context}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.\n\n                            Question: {question} Short answer:\n                            '
    else:
        user_prompt = f'Based on the context: {context}, write an answer in the form of a short phrase for the following question. Answer with exact words from the context whenever possible.\n\n                            Question: {question} Short answer:\n                            '
    return user_prompt
