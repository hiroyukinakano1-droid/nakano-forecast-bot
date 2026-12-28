# nakano-forecast-bot

An automated forecasting bot for Metaculus FutureEval and compatible tournaments.

1. A research model searches the web and opens sources, then reviews its own notes and fills the gaps.
2. Three different models forecast from the same notes.
3. The forecasts are averaged (simple mean) and submitted.

Spending limits per question, per run and per season are enforced in code. Nothing is submitted on a schedule until the repository variable `BOT_ARMED` is `true`.

## Run

- Secrets: `METACULUS_TOKEN`, `OPENROUTER_API_KEY`
- Variables: `BOT_ARMED`, `TOURNAMENTS`
- Test: Actions → 予測ロボット → Run workflow → `test`

## Credits

Built on [Metaculus/metac-bot-template](https://github.com/Metaculus/metac-bot-template). The research design draws on [No-Stream/nostreambot-metaculus-bot](https://github.com/No-Stream/nostreambot-metaculus-bot) (MIT). See the `LICENSE-*.txt` files.
