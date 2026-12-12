import random

from brainstorm_output.aspects import lap_at, res_at
from brainstorm_output.categories import lap_ac, res_ac
from brainstorm_output.objects import lap_objects, res_objects
from brainstorm_output.opinions import lap_opinions, res_opinions
from brainstorm_output.sentiments import sentiments
from prompts.keypoint_driven import generate_prompt
from prompts.templates import get_input_template
from utils.utils import data_file, output_path, read_json, write_json


def get_keypoint_prompts(
    domain,
    dataset,
    seed,
    num_shots,
    num_samples,
    num_examples,
):
    train = read_json(data_file(domain, f"sample{num_shots}_{dataset}.json"))
    train = [example for example in train if example["aspects"]]
    if "res" in domain:
        objects = res_objects
        categories = res_ac
        aspects = [aspect for values in res_at.values() for aspect in values]
        opinions = res_opinions
        domain_name = "restaurant"
    else:
        objects = lap_objects
        categories = lap_ac
        aspects = [aspect for values in lap_at.values() for aspect in values]
        opinions = lap_opinions
        domain_name = "laptop"

    random.seed(seed)
    output = []
    for index in range(num_samples):
        object_name = random.choice(objects)
        aspect_name = random.choice(aspects)
        category = random.choice(categories)
        opinion = random.choice(opinions[category])
        sentiment = random.choice(sentiments)
        examples = [random.choice(train) for _ in range(num_examples)]
        sentiment_text = (
            f"{sentiment} ({opinion[1]})"
            if sentiment == "a consistent sentiment"
            else sentiment
        )
        prompt = (
            generate_prompt.replace("{domain}", domain_name)
            .replace("{object}", object_name)
            .replace("{aspect}", aspect_name)
            .replace("{category}", category)
            .replace("{opinion}", opinion[0])
            .replace("{sentiment}", sentiment_text)
        )
        for example in examples:
            label = [
                [aspect["target"], aspect["polarity"]]
                for aspect in example["aspects"]
            ]
            prompt += get_input_template(example) + f"{label}\n\n"
        output.append(
            {
                "ID": index,
                "object": object_name,
                "aspect": aspect_name,
                "category": category,
                "opinion": opinion,
                "sentiment": sentiment,
                "examples": examples,
                "prompt_gen": prompt + "Sentence: ",
            }
        )

    write_json(
        output_path("prompts", f"keypoint_{domain}_{dataset}{num_shots}.json"),
        output,
    )
    return output
