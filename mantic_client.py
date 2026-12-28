"""Mantic（competitions.mantic.com）の大会につなぐ窓口。Metaculusと同じ形のAPIなので、違う所だけ直す。

違い（出典：No-Stream/nostreambot-metaculus-bot の metaculus_bot/mantic.py と docs/operations.md、MITライセンス）
  1. 一覧の種類の絞り込みに数値問題の別名が使われるため、絞り込みをせずに取る
  2. 数値問題の種類名が quantitative で届くことがあるので、discrete に直して読む
  3. 問題のURLが metaculus.com になってしまうので書き直す
"""
import asyncio
import copy

from forecasting_tools.helpers.metaculus_client import ApiFilter, MetaculusClient

SITE = "https://competitions.mantic.com"


def as_discrete(post: dict) -> dict:
    post = copy.deepcopy(post)
    for q in (post.get("group_of_questions") or {}).get("questions", []) + [post.get("question") or {}]:
        if q.get("type") == "quantitative":
            q["type"] = "discrete"
    return post


class ManticClient(MetaculusClient):
    def __init__(self, token: str, timeout: int = 30):
        super().__init__(base_url=f"{SITE}/api", token=token, timeout=timeout)

    def get_all_open_questions_from_tournament(self, tournament_id, group_question_mode="unpack_subquestions"):
        f = ApiFilter(allowed_tournaments=[tournament_id], allowed_statuses=["open"], allowed_types=[], group_question_mode=group_question_mode)
        return asyncio.run(self.get_questions_matching_filter(f, num_questions=1000, error_if_question_target_missed=False))

    def _post_json_to_questions_while_handling_groups(self, post_json_from_api, group_question_mode):
        qs = super()._post_json_to_questions_while_handling_groups(as_discrete(post_json_from_api), group_question_mode)
        for q in qs:
            q.page_url = f"{SITE}/questions/{q.id_of_post}/"
        return qs
