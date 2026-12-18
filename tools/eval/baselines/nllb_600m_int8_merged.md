# Translation Evaluation Baseline — `nllb-200-distilled-600m-int8-merged`

- **Dataset:** `tools\eval\eval_baseline_50.csv` (50 rows)
- **Metrics:** chrF++ (primary, `word_order=2`), BLEU (secondary)
- **PC CPU Latency:** mean `133.95 ms`, median `132.81 ms`, p95 `209.88 ms`

## Summary Splits

| Split | N | chrF++ | BLEU |
| :--- | :---: | :---: | :---: |
| **Overall** | 50 | **60.41** | 38.13 |
| `si->en` | 25 | 66.40 | 49.19 |
| `en->si` | 25 | 54.56 | 23.13 |
| **Colombo slang subset** | 5 | **48.64** | 27.76 |

## By Register Tag

| Register Tag | N | chrF++ | BLEU |
| :--- | :---: | :---: | :---: |
| `colombo_slang` | 5 | 48.64 | 27.76 |
| `general` | 45 | 61.38 | 39.18 |

## Per-Sentence Scores

| # | Dir | Register | chrF++ | ms | Source | Reference | Hypothesis |
| :---: | :---: | :--- | :---: | :---: | :--- | :--- | :--- |
| 1 | `si->en` | `colombo_slang` | 19.84 | 139.8 | මීටරේට යන්න පුළුවන්ද? | Can we go by the meter? | Can you get to the subway? |
| 2 | `si->en` | `general` | 54.01 | 174.0 | කොළඹ කොටුවට රුපියල් පන්සීයයි. | It is five hundred rupees to Colombo Fort. | Five hundred rupees for the Colombo fort. |
| 3 | `si->en` | `general` | 100.00 | 74.2 | කරුණාකරලා මෙතනින් නවත්තන්න. | Please stop here. | Please stop here. |
| 4 | `si->en` | `colombo_slang` | 100.00 | 89.8 | මේක කීයද? | How much is this? | How much is this? |
| 5 | `si->en` | `general` | 41.81 | 109.1 | මිරිස් අඩුවෙන් දාන්න. | Put less chili. | Put less of the butter. |
| 6 | `si->en` | `general` | 36.64 | 105.3 | බිල ගේන්න පුළුවන්ද? | Could you bring the bill? | Can I get the bill? |
| 7 | `si->en` | `general` | 100.00 | 131.6 | වතුර බෝතලයක් දෙන්න. | Give me a bottle of water. | Give me a bottle of water. |
| 8 | `si->en` | `general` | 100.00 | 88.7 | බොහොම ස්තූතියි. | Thank you very much. | Thank you very much. |
| 9 | `si->en` | `general` | 100.00 | 88.4 | කොහෙද යන්නේ? | Where are you going? | Where are you going? |
| 10 | `si->en` | `general` | 100.00 | 64.2 | දකුණට හැරෙන්න. | Turn right. | Turn right. |
| 11 | `si->en` | `general` | 100.00 | 62.9 | වමට හැරෙන්න. | Turn left. | Turn left. |
| 12 | `si->en` | `general` | 77.25 | 78.1 | කෙලින්ම යන්න. | Go straight. | Go straight ahead. |
| 13 | `si->en` | `general` | 36.89 | 141.4 | මේක ටිකක් අඩු කරන්න පුළුවන්ද? | Can you reduce the price of this a little? | Can you cut this down a little bit? |
| 14 | `si->en` | `general` | 43.93 | 117.9 | දුම්රිය ස්ථානය කොහෙද? | Where is the railway station? | Where's the train station? |
| 15 | `si->en` | `general` | 35.51 | 107.9 | අද කාලගුණය හරිම රස්නෙයි. | The weather is very hot today. | It's hot today. |
| 16 | `si->en` | `general` | 56.47 | 86.6 | මට කෝපි එකක් ඕනේ. | I want a coffee. | I need a coffee. |
| 17 | `si->en` | `general` | 100.00 | 114.9 | සීනි නැතුව තේ එකක් දෙන්න. | Give me a tea without sugar. | Give me a tea without sugar. |
| 18 | `si->en` | `general` | 69.37 | 198.2 | ගාල්ලට යන්න කොච්චර වෙලා යනවද? | How long does it take to go to Galle? | How long does it take to get to the gallows? |
| 19 | `si->en` | `general` | 70.46 | 159.3 | මට සිංහල ටිකක් විතරයි තේරෙන්නේ. | I only understand a little Sinhala. | I only understand a little bit of the language. |
| 20 | `si->en` | `general` | 42.45 | 108.6 | කරුණාකරලා ටිකක් හිමින් කියන්න. | Please speak a little slowly. | Please say it slowly. |
| 21 | `si->en` | `general` | 79.89 | 146.3 | ළඟම ඖෂධහල කොහෙද? | Where is the nearest pharmacy? | Where's the nearest pharmacy? |
| 22 | `si->en` | `general` | 57.30 | 118.1 | මට කාඩ් එකෙන් ගෙවන්න පුළුවන්ද? | Can I pay by card? | Can I pay with the card? |
| 23 | `si->en` | `general` | 100.00 | 108.0 | විනාඩි පහක් ඉන්න පුළුවන්ද? | Can you wait five minutes? | Can you wait five minutes? |
| 24 | `si->en` | `general` | 43.34 | 136.6 | මේ බස් එක මහනුවරට යනවද? | Does this bus go to Kandy? | Is this bus going to the city? |
| 25 | `si->en` | `general` | 100.00 | 74.2 | ඔබට කොහොමද? | How are you? | How are you? |
| 26 | `en->si` | `colombo_slang` | 73.03 | 132.5 | Can we go by the meter? | මීටරේට යන්න පුළුවන්ද? | අපිට මීටරයට යන්න පුළුවන්ද? |
| 27 | `en->si` | `general` | 71.23 | 143.9 | Please stop right here. | කරුණාකරලා මෙතනින් නවත්තන්න. | කරුණාකරලා මෙතන නවත්තන්න. |
| 28 | `en->si` | `colombo_slang` | 29.81 | 78.6 | How much is this? | මේක කීයද? | මේක කොච්චරද? |
| 29 | `en->si` | `general` | 39.04 | 120.4 | Could I get the bill, please? | බිල ගේන්න පුළුවන්ද? | මට බිල දෙන්න පුලුවන්ද? |
| 30 | `en->si` | `general` | 64.01 | 228.5 | One bottle of cold water, please. | සීතල වතුර බෝතලයක් දෙන්න. | සීතල වතුර බෝතලයක්, කරුණාකරලා. |
| 31 | `en->si` | `general` | 10.58 | 199.6 | Not too spicy, please. | මිරිස් අඩුවෙන් දාන්න. | ගොඩක් කුළුබඩුවක් නැතුව, කරුණාකරලා. |
| 32 | `en->si` | `general` | 58.26 | 76.6 | Thank you very much. | බොහොම ස්තූතියි. | බොහොම ස්තුතියි. |
| 33 | `en->si` | `general` | 34.60 | 87.0 | Where is the train station? | දුම්රිය ස්ථානය කොහෙද? | කෝච්චිය කොහෙද? |
| 34 | `en->si` | `general` | 52.26 | 144.2 | Turn left at the next junction. | ඊළඟ හන්දියෙන් වමට හැරෙන්න. | ඊළඟ පාරේ වමට හැරෙන්න. |
| 35 | `en->si` | `general` | 47.67 | 87.6 | Go straight ahead. | කෙලින්ම ඉදිරියට යන්න. | කෙලින්ම යන්න. |
| 36 | `en->si` | `general` | 19.96 | 191.1 | How far is Colombo Fort from here? | මෙතන ඉඳන් කොළඹ කොටුවට කොච්චර දුරද? | කොලොම්බෝ ෆෝට් කොතරම් දුරද? |
| 37 | `en->si` | `general` | 86.08 | 210.6 | Can I pay by credit card? | මට ක්‍රෙඩිට් කාඩ් එකෙන් ගෙවන්න පුළුවන්ද? | මට ක් රෙඩිට් කාඩ් එකෙන් ගෙවන්න පුළුවන්ද? |
| 38 | `en->si` | `general` | 100.00 | 161.6 | Please wait five minutes. | කරුණාකරලා විනාඩි පහක් ඉන්න. | කරුණාකරලා විනාඩි පහක් ඉන්න. |
| 39 | `en->si` | `general` | 58.81 | 148.5 | I am looking for a good hotel. | මම හොඳ හෝටලයක් හොයනවා. | මම හොයන්නේ හොඳ හෝටලයක්. |
| 40 | `en->si` | `general` | 26.26 | 161.2 | What time does the bus leave? | බස් එක කීයටද පිටත් වෙන්නේ? | බස් එක යන්නෙ කොයි පැයේද? |
| 41 | `en->si` | `general` | 42.95 | 135.0 | I only speak a little Sinhala. | මට සිංහල ටිකක් විතරයි කතා කරන්න පුළුවන්. | මම සිංහල කතා කරන්නේ ටිකක් විතර. |
| 42 | `en->si` | `general` | 78.48 | 151.5 | Please speak slowly. | කරුණාකරලා හිමින් කතා කරන්න. | කරුණාකරලා හෙමින් කතා කරන්න. |
| 43 | `en->si` | `general` | 63.37 | 195.6 | Where can I buy a SIM card? | මට සිම් කාඩ් එකක් ගන්න පුළුවන් කොහෙන්ද? | මට SIM කාඩ් එකක් කොහෙන්ද ගන්න පුළුවන්? |
| 44 | `en->si` | `general` | 54.14 | 209.0 | Two cups of tea with milk, please. | කිරි තේ කෝප්ප දෙකක් දෙන්න. | තේ කෝප්ප දෙකක් කිරි එක්ක, කරුණාකරලා. |
| 45 | `en->si` | `general` | 79.83 | 133.1 | Is the Wi-Fi working here? | මෙතන වයිෆයි වැඩ කරනවද? | වයිෆයි වැඩ කරනවද? |
| 46 | `en->si` | `colombo_slang` | 22.16 | 219.6 | How much for one kilogram of mangoes? | අඹ කිලෝ එකක් කීයද? | කිලෝග් රෑම් එකක් මෑන්ගෝ වලට කොච්චරද? |
| 47 | `en->si` | `general` | 56.09 | 186.6 | I need to go to the airport. | මට ගුවන්තොටුපළට යන්න ඕනේ. | මට ගුවන් තොටුපොළට යන්න වෙනවා. |
| 48 | `en->si` | `general` | 64.46 | 171.7 | Good morning, how are you? | සුබ උදෑසනක්, ඔබට කොහොමද? | සුබ උදෑසනක්, කොහොමද ඔයාට? |
| 49 | `en->si` | `general` | 51.35 | 171.3 | Excuse me, where is the restroom? | සමාවෙන්න, වැසිකිළිය කොහෙද? | සමාවෙන්න, ටොයිලට් එක කොහෙද? |
| 50 | `en->si` | `general` | 37.10 | 128.1 | That is too expensive. | ඒක ගොඩක් ගණන් වැඩියි. | ඒක ගොඩක් මිල අධිකයි. |
