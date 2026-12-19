# Phase D: Sinhala STT WER/CER Benchmark

- **Dataset:** `SPEAK-ASR/openslr-sinhala-asr` (`test-00000-of-00003.parquet`, 25 diverse speakers, 98.2s total audio)
- **Device:** Windows PC CPU (`torch 2.13.0+cpu`, FP32, forced `language=si`, `task=transcribe`)

## Summary

| Model | WER % | CER % | Word Edits | Mean Latency | RTF |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `openai/whisper-base` *(S24 baseline)* | **165.09%** | **188.96%** | 175/106 | 738 ms | 0.19x |
| `SinhaSpeech/whisper-small-sinhala-run12-best` | **23.58%** | **3.01%** | 25/106 | 2477 ms | 0.63x |

## Per-Utterance Comparison

| # | Audio ID | Reference | `whisper-base` (WER) | `SinhaSpeech-small` (WER) |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `3bb010bb4e` | ව්‍යාපාර කටයුතුවලින් විශේෂ වාසි ගෙන දෙයි. | viyapara kati uthuvali nvi shesha vasige nade. (117%) | ව්‍යාපාර කටයුතුවලින් විශේෂ වාසි ගෙන දෙයි. (0%) |
| 2 | `5f804414b4` | අනතුරුව කළ ප්‍රශ්න කිරීමේදී | Anaturuva kaalaprasana kiri meethi. (100%) | අනතුරු ව කළ ප්‍රශ්න කිරීමේ දී (100%) |
| 3 | `1027cdf4c8` | ඒත් සමහර අළුත් සින්දු වල | et samhara alut sin duele. (100%) | ඒත් සමහර අළුත් සින්දුවල (40%) |
| 4 | `9d3b067e72` | සිත නිවන ලෝකයෙහි | kuhi (100%) | සිත නිවන ලෝකයෙහි (0%) |
| 5 | `8ee115dc30` | මේ පිටු අතර පවතී | Me pitu atrapavati. (100%) | මේ පිටු අතර පවතී (0%) |
| 6 | `45f0c4b97c` | ඔලුවට අරන් වෙන්නැති | 1 uv. (100%) | ඔළුවට අරන් වෙන්න ඇති. (100%) |
| 7 | `e8fa93134b` | ගිහින් තේරුමක් නෑ. | Gheen Teeru mat ne. (133%) | ගිහින් තේරුමක් නෑ. (0%) |
| 8 | `d4ec463924` | මම පොඩි එකාට තිබ්බා. | maan podi ek adati ba? (125%) | මං පොඩි එකාට තිබ්බා (25%) |
| 9 | `0bbfaeb35c` | එය විවෘත යමක්, | aivute yama. (100%) | එය විවෘත යමක්, (0%) |
| 10 | `112244582c` | අපේ හිතේ ඕනෑම ස්වරූපයකින් | ape hite o na masoraupe ikim (150%) | අපේ හිතේ ඕනෑ ම ස්වරූපයකින් (50%) |
| 11 | `e663443988` | එල්ලූම් ගහ ඕනේ | Elunga hao nui. (100%) | එල්ලූම් ගහ ඕනේ (0%) |
| 12 | `4d0c20d302` | ඔය අතරෙ තමයි | Oja atreda maj. (100%) | ඔය අතරේ තමයි (33%) |
| 13 | `58cf4d7836` | මිහින්තලය, සෑගිරිය යන නම් වලින් හඳුන්වනු ලැබේ. | minte le saegiri aranambali nandunalabai (100%) | මිහින්තලයේ සෑගිරිය යන නම්වලින් හඳුන්වනු ලැබේ. (43%) |
| 14 | `d7033ae466` | එවිට ආයුෂ්මත් ආනන්දයන් වහන්සේට | Aayushmatanandyan mhansaita. (100%) | එවිට ආයුෂ්මත් ආනන්දයන් වහන්සේට (0%) |
| 15 | `e8d6a74b3b` | හැමෝටම එක ජම්පරේ අන්දන්න | hamo tam ek ka jumpare aandana. (150%) | හැමෝට ම එක ජම්පරේ අන්දන්න (50%) |
| 16 | `606682299e` | මෙයින් වඩාත් පැහැදිළි වන කරුණක් වන්නේ | kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare kare (1067%) | මෙයින් වඩාත් පැහැදිලි වන කරුණක් වන්නේ (17%) |
| 17 | `7e671a4525` | එදින සවස සිට | eididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididididid (100%) | එදින සවස සිට (0%) |
| 18 | `532af7f433` | එපමණකින්ම සිත සංසුන් කරගන්ට | Saute till saute. (100%) | එපමණකින් ම සිත සංසුන් කරගන්ට (50%) |
| 19 | `86e8ac514c` | උණු වතුර කෝප්පයකට අබ කුඩු දමා | unumatur ko peakate aba kududama. (100%) | උණු වතුර කෝප්පයකට අබ කුඩු දමා (0%) |
| 20 | `cc7f5d8a93` | සූක්ෂ්ම ලාම්පු විශේෂයක් | Shok Samalambu, Shesha. (100%) | සූක්ෂම ලාම්පු විශේෂයක් (33%) |
| 21 | `abdb9e5a80` | එකල රජයේ භූක්තියට පමණක් සීමා වී තිබූ | kailaradye buktiele pa manasima vitibu. (100%) | එකල රජයේ භුක්තියට පමණක් සීමා වී තිබූ (14%) |
| 22 | `c206a80cf7` | අපිදු අප්‍රමාදිව කුසල් දහම්හි නිරත වෙමු. | Apido apra maadivak kusal dhahmi ni ratavemo. (117%) | අපිදු අප්‍රමාදී ව කුසල් දහම්හි නිරත වෙමු. (33%) |
| 23 | `ccaa9834a6` | එම සෙල් ලිපිවල | hema sel di kyu la (167%) | එම සෙල් ලිපිවල (0%) |
| 24 | `9827a6d268` | මේ මෑතක් වන තුරුම | mime tako na turuma. (100%) | මේ මෑතක් වන තුරුම (0%) |
| 25 | `6a9e29b574` | බුද්ධ දේශනාවේ සඳහන් වනවා. | Budhade Shanaamei Sandahan Vada Mah. (125%) | බුද්ධ දේශනාවේ සඳහන් වනවා. (0%) |
