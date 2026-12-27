import logging

import ollama
import pydantic
from pydantic import BaseModel

logger = logging.getLogger(__name__)
MODEL = "llama3.2:3b"


class Order(BaseModel):
    name: str
    email: str
    order_id: int


def extract_order(email: str, max_attempts: int = 3) -> Order | None:
    messages = [
        {
            "role": "system",
            "content": "You are model to generate output in a JSON Only. we want to you to extract the important things like name, email and order id from the given long string into the JSON Format only. If you dont find any useful information you simply print empty json or Null in front of that json key",
        },
        {"role": "user", "content": email},
    ]
    for i in range(max_attempts):
        logger.info("Attempt %d of %d", i + 1, max_attempts)

        response = ollama.chat(
            model=MODEL,
            messages=messages,
            format=Order.model_json_schema(),
            options={"temperature": 0},
        )

        output = response.message.content or ""
        logger.debug("Raw model output: %s", output)

        messages.append({"role": "assitant", "content": output})
        try:
            p = Order.model_validate_json(output)
            logger.info("Valid output: %s", p)
            return p
        except pydantic.ValidationError as e:
            logger.warning("Invalid output on attempt %d, retrying: %s", i + 1, e)
            messages.append(
                {
                    "role": "user",
                    "content": f"That was not valid JSON: {e!s}. Reply with ONLY a JSON object with keys name, email, order_id.",
                }
            )

    logger.error(
        "Model couldn't extract the information after %d attempts", max_attempts
    )
    return None


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    logging.getLogger("httpx").setLevel(
        logging.WARNING
    )  # hide httpx's per-request INFO lines

    demo = """hi there, this is priya sharma, my order #48213 never arrived!!
you can reach me at priya.s@example.com. pls fix asap"""

    logger.info("Running extract_order on: %s", demo)
    output = extract_order(demo)
    print(output)
