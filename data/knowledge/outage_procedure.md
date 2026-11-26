# Outage procedure (platform knowledge document; illustrative, written for the prototype)

When a hub loses grid power or connectivity, its edge node keeps recording events in a local outbox. The events are replayed in order when the connection returns, so no sale, delivery or stock count is lost.

While a hub is offline, it makes no offers, and the Orchestrator moves its waiting consumer orders to the nearest online hub that has the stock, whichever company owns it. The order keeps the price the customer agreed.

Retailers continue to sell during an outage. Their sales are synchronised when the connection returns, and the end-of-day stock count corrects any remaining difference. If the internet or the language model is unavailable, the platform reads messages with its rules and USSD keeps working.
