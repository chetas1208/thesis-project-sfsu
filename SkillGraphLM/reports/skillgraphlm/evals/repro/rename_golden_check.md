# Rename golden check (SkillLLM_v2 -> SkillGraphLM)

Old = committed `main:SkillLLM_v2_stage2/reports/skillllm_v2/evals/<layer>/results.json`; new = this worktree after a full run of `scripts/evals/run_research_evals.sh`.
Records are matched by identity key; value, ci_low, ci_high, n_units, status compared at |d| < 1e-09.

**7789 records compared: 7648 identical, 141 different** (record-count mismatches: 0 only in old, 306 only in new). Numeric/text leaves inside `details`: 62427 compared, 60368 identical.

| layer | old | new | identical | different | only new | only old | detail diffs | provenance sha diffs |
|---|---|---|---|---|---|---|---|---|
| L01_extraction | 1370 | 1553 | 1369 | 1 | 183 | 0 | 212 | 8 |
| L02_generalization | 747 | 846 | 747 | 0 | 99 | 0 | 0 | 2 |
| L03_robustness | 329 | 329 | 329 | 0 | 0 | 0 | 0 | 235 |
| L04_calibration | 1409 | 1409 | 1409 | 0 | 0 | 0 | 0 | 155 |
| L05_wrapper | 826 | 826 | 826 | 0 | 0 | 0 | 0 | 5320 |
| L06_linking | 828 | 828 | 828 | 0 | 0 | 0 | 0 | 7 |
| L07_compaction | 560 | 560 | 560 | 0 | 0 | 0 | 0 | 1120 |
| L08_graph_retrieval | 174 | 174 | 174 | 0 | 0 | 0 | 0 | 0 |
| L09_course_rec | 385 | 385 | 379 | 6 | 0 | 0 | 0 | 2 |
| L10_significance | 1056 | 1080 | 922 | 134 | 24 | 0 | 1847 | 493 |
| L11_human_eval | 57 | 57 | 57 | 0 | 0 | 0 | 0 | 1 |
| L12_systems | 48 | 48 | 48 | 0 | 0 | 0 | 0 | 0 |

## Differing records

- L01_extraction [1311] all / nervaluate_oracle_agreement: [('n_units', 22, 25)]
- L09_course_rec [322] Full-noPrereq (ablation) / ndcg@10[SG-v1]: [('value', 0.6785035567704375, 0.6784836352656617), ('ci_high', 0.704709328539064, 0.7047088305014445)]
- L09_course_rec [325] Full-noPrereq (ablation) / prereq_violation_rate[SG-v1]: [('value', 0.4811111111111111, 0.4819444444444444), ('ci_low', 0.44235937500000005, 0.44326215277777775), ('ci_high', 0.517640625, 0.5184045138888889)]
- L09_course_rec [355] SkillGraphLM Full vs Full-noPrereq (ablation) / delta_prereq_violation_rate[SG-v1 all]: [('value', -0.4811111111111111, -0.4819444444444444), ('ci_low', -0.517640625, -0.5184045138888889), ('ci_high', -0.44235937500000005, -0.44326215277777775)]
- L09_course_rec [356] SkillGraphLM Full vs Full-noPrereq (ablation) / delta_ndcg@10[SG-v1 all]: [('value', 0.14693082842658262, 0.14695074993135848), ('ci_low', 0.1275825374620462, 0.12759679813875638), ('ci_high', 0.16656094402966443, 0.16658086553444032)]
- L09_course_rec [357] SkillGraphLM Full vs Full-noPrereq (ablation) / delta_prereq_violation_rate[SG-v1 needs prerequisite hop]: [('value', -0.5528619528619528, -0.5538720538720538), ('ci_low', -0.5898211279461278, -0.5903388047138046), ('ci_high', -0.516327861952862, -0.5175862794612797)]
- L09_course_rec [358] SkillGraphLM Full vs Full-noPrereq (ablation) / delta_ndcg@10[SG-v1 needs prerequisite hop]: [('value', 0.1774380779477334, 0.1774622466768777), ('ci_low', 0.1567273693424069, 0.1567763065213431), ('ci_high', 0.19813816651502614, 0.19816184507037055)]
- L10_significance [117] bert_baseline vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.5539993816842044, -0.5539021851466059), ('ci_high', -0.5110915263442148, -0.510905573104713)]
- L10_significance [118] bert_baseline vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.28966590417363725, -0.2896060984534461), ('ci_high', -0.24933231453266735, -0.24927801561341845)]
- L10_significance [119] full_cag_graph vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.001369554556092889, -0.0014260249554366444), ('ci_high', 0.003565856919991117, 0.0036003600360036137)]
- L10_significance [120] full_cag_graph vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.0011312806654980578, -0.001146880169465514), ('ci_high', 0.0005029380123509064, 0.0005083225734063834)]
- L10_significance [121] gliner_baseline vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.6167542731930362, -0.6167674063872284), ('ci_high', -0.5602546793467374, -0.5605238921752683)]
- L10_significance [122] gliner_baseline vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.692730415365078, -0.6926236657396887)]
- L10_significance [123] gpu_anchor_test_rerun vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_high', 0.003076246978686026, 0.0030782761653475044)]
- L10_significance [124] gpu_anchor_test_rerun vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_high', 0.0002727668311119924, 0.00027110947109787453)]
- L10_significance [125] gpu_bert_fair vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.058692326184224486, -0.05817942818817523), ('ci_high', -0.016146048369800936, -0.016152824499968577)]
- L10_significance [126] gpu_bert_fair vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', 0.000903401789453917, 0.0009366488853289612)]
- L10_significance [127] gpu_bert_fair_run_bert-base-cased_s42 vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.07152411082793075, -0.07152372766307669), ('ci_high', -0.029148136866062435, -0.02912153015875274)]
- L10_significance [128] gpu_bert_fair_run_bert-base-cased_s42 vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.015789949064374253, -0.01580304381805553), ('ci_high', 0.015719953042462764, 0.015773817367522036)]
- L10_significance [129] gpu_bert_fair_run_bert-base-cased_s43 vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.07812821795215275, -0.07787360776478847), ('ci_high', -0.03338444569188803, -0.03313001831383944)]
- L10_significance [130] gpu_bert_fair_run_bert-base-cased_s43 vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.018576630902638724, -0.019105254092231072), ('ci_high', 0.01383444411672452, 0.01370005650022399)]
- L10_significance [131] gpu_bert_fair_run_bert-base-cased_s44 vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.08052020143597993, -0.08058386012782592), ('ci_high', -0.03732778322966679, -0.03739160812304876)]
- L10_significance [132] gpu_bert_fair_run_bert-base-cased_s44 vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.020421270231748556, -0.020337413243806446), ('ci_high', 0.011750698074346033, 0.011735883494137456)]
- L10_significance [133] gpu_bert_fair_run_jjzha__jobbert-base-cased_s42 vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.056976119028915084, -0.05688201624591227), ('ci_high', -0.015906496877434173, -0.015810477010683388)]
- L10_significance [134] gpu_bert_fair_run_jjzha__jobbert-base-cased_s42 vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', 0.0010448087567003217, 0.0009391305206972733), ('ci_high', 0.028171413293094805, 0.028324559817882733)]
- L10_significance [135] gpu_bert_fair_run_jjzha__jobbert-base-cased_s43 vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.05998570741732623, -0.059821101644603636), ('ci_high', -0.017137350532275164, -0.01722845281095009)]
- L10_significance [136] gpu_bert_fair_run_jjzha__jobbert-base-cased_s43 vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_high', 0.029731351038741582, 0.02995796379626814)]
- L10_significance [137] gpu_bert_fair_run_jjzha__jobbert-base-cased_s44 vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.0723085311149596, -0.07225192566942773), ('ci_high', -0.028895210658172132, -0.029059829059829068)]
- L10_significance [138] gpu_bert_fair_run_jjzha__jobbert-base-cased_s44 vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.001855727595580059, -0.0019242930134257819), ('ci_high', 0.02655847357420038, 0.026614609177855075)]
- L10_significance [141] mistral_gliner_taxonomy vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.002272627749957512, -0.0023126702542719535), ('ci_high', 0.002281801833754038, 0.0023823843812575962)]
- L10_significance [142] mistral_gliner_taxonomy vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.0011453071806712956, -0.0011269344048048247), ('ci_high', 0.0005053669109922332, 0.0005029093587889388)]
- L10_significance [143] qlora_loop_v1 vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.03379341516655243, -0.033136652294402436), ('ci_high', 0.0067095462402810835, 0.007542335628911712)]
- L10_significance [144] qlora_loop_v1 vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.020038028003726338, -0.019574205501465713), ('ci_high', 0.013075022122507662, 0.01290918895155091)]
- L10_significance [145] qlora_loop_v2 vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.029378357667631416, -0.02933596978557873), ('ci_high', 0.011302002055341931, 0.011736665693381831)]
- L10_significance [146] qlora_loop_v2 vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.008801647016162706, -0.008336268259227286), ('ci_high', 0.023512384620641757, 0.023677872008698198)]
- L10_significance [147] qlora_loop_v3 vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.04666296807439707, -0.046749435991668586), ('ci_high', -0.005882731130255836, -0.006090474718572381)]
- L10_significance [148] qlora_loop_v3 vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.03413655695056306, -0.03398870065831727), ('ci_high', -0.001935627235555737, -0.0017741478805967104)]
- L10_significance [149] qlora_loop_v4 vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.0038580246913579863, -0.003410435576556181), ('ci_high', 0.03365098738931627, 0.03323726757200507)]
- L10_significance [150] qlora_loop_v4 vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', 0.004024972097431689, 0.0053254408699898725), ('ci_high', 0.03686767019190629, 0.03639481119100818)]
- L10_significance [151] safe_wrapper vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.0005212076815539479, -0.0005838113281788626), ('ci_high', 0.004210691183255233, 0.004112147012626299)]
- L10_significance [152] safe_wrapper vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.0005195509252957642, -0.0005236608383492047), ('ci_high', 0.000690949249522621, 0.0007102534709952923)]
- L10_significance [153] safe_wrapper_boundary_refiner vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', 0.0008835725850451226, 0.0008976385293708589), ('ci_high', 0.004193406624901752, 0.004277624136260982)]
- L10_significance [154] safe_wrapper_boundary_refiner vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_high', 0.00027193760272969936, 0.0002699282822281601)]
- L10_significance [155] safe_wrapper_full_cag_graph vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.00042831377478014243, -0.00044157780782372313), ('ci_high', 0.004190142469993607, 0.004133807028921521)]
- L10_significance [156] safe_wrapper_full_cag_graph vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.0005433511831335336, -0.0005079207171535538), ('ci_high', 0.0007045837173050851, 0.0006794377273143803)]
- L10_significance [157] safe_wrapper_mistral_gliner_taxonomy vs mistral_lora / delta_exact_span_counts:micro_f1[population=subset974]: [('ci_low', -0.002319818166972687, -0.0022922393521940254), ('ci_high', 0.0009212064029849865, 0.0010144927536231974)]
- L10_significance [158] safe_wrapper_mistral_gliner_taxonomy vs mistral_lora / delta_exact_span_counts:token_micro_f1[population=subset974]: [('ci_low', -0.0006089858949269722, -0.0006204696220704076), ('ci_high', 0.0005856674825401864, 0.0005640155084687404)]
- L10_significance [159] bert_baseline vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.48340878386673836, -0.48208668279111144), ('ci_high', -0.42129946444943844, -0.4212468235737985)]
- L10_significance [160] full_cag_graph vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.0019339803179998505, -0.002175207827508574), ('ci_high', 0.006506710044733577, 0.006795889126870902)]
- L10_significance [161] gliner_baseline vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.7016871547047194, -0.7028528323174468), ('ci_high', -0.6298612630675466, -0.6301479016646905)]
- L10_significance [162] gpu_anchor_test_rerun vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_high', 0.0056067280736884495, 0.005573248407643283)]
- L10_significance [163] gpu_bert_fair vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.06999607905260741, -0.06921671906184179), ('ci_high', -0.012098521778045157, -0.011837031947592336)]
- L10_significance [164] gpu_bert_fair_run_bert-base-cased_s42 vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.0726188891272137, -0.07103037293348713), ('ci_high', -0.010442240646881373, -0.009946132920172213)]
- L10_significance [165] gpu_bert_fair_run_bert-base-cased_s43 vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.08363454073684584, -0.08367276723488237), ('ci_high', -0.02143521281172378, -0.021387549493404934)]
- L10_significance [166] gpu_bert_fair_run_bert-base-cased_s44 vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.06889690525341075, -0.06890008266912895), ('ci_high', -0.00815034853164831, -0.008043496451270005)]
- L10_significance [167] gpu_bert_fair_run_jjzha__jobbert-base-cased_s42 vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.06878099994576214, -0.06981312721123922), ('ci_high', -0.011025569428377735, -0.012040697326232919)]
- L10_significance [168] gpu_bert_fair_run_jjzha__jobbert-base-cased_s43 vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.05630924532988313, -0.057701550583428185), ('ci_high', 0.0033603157765563774, 0.004784682344077251)]
- L10_significance [169] gpu_bert_fair_run_jjzha__jobbert-base-cased_s44 vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.05662817953478749, -0.056108814290144804), ('ci_high', 5.139989762925623e-06, 0.00016645469701348503)]
- L10_significance [171] mistral_gliner_taxonomy vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.002493392019104479, -0.0023743207129708344), ('ci_high', 0.005736586761354023, 0.0055792765595906735)]
- L10_significance [172] qlora_loop_v1 vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.05029114668258683, -0.05020243159179383), ('ci_high', 0.007258752177608518, 0.008283730158730185)]
- L10_significance [173] qlora_loop_v2 vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.040117054494672955, -0.040936294871305345), ('ci_high', 0.01812666530026652, 0.019467215795657022)]
- L10_significance [174] qlora_loop_v3 vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.05351267435543372, -0.051367890887133005), ('ci_high', 0.00766824740187666, 0.007529111746090278)]
- L10_significance [175] qlora_loop_v4 vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.014183452899345306, -0.014934810098984008), ('ci_high', 0.03532953365553404, 0.034832147575556194)]
- L10_significance [176] safe_wrapper vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.0005767611401414907, -0.0001650770232813903), ('ci_high', 0.0077303926570406745, 0.00762028939570758)]
- L10_significance [177] safe_wrapper_boundary_refiner vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', 0.000603489693802306, 0.0006067755472844993), ('ci_high', 0.006209289819108732, 0.006322180003099698)]
- L10_significance [178] safe_wrapper_full_cag_graph vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.0004282259626856577, -0.0006073063026896808), ('ci_high', 0.007508029255592685, 0.00768662888190752)]
- L10_significance [179] safe_wrapper_mistral_gliner_taxonomy vs mistral_lora / delta_exact_span_counts:micro_f1[label=HARD_SKILL][population=subset974]: [('ci_low', -0.00254704150791607, -0.0025977694307665056), ('ci_high', 0.003053141377551305, 0.0032640484459880437)]
- L10_significance [180] bert_baseline vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.5882620745486964, -0.5885151552713302), ('ci_high', -0.5259212554294521, -0.5259022612140035)]
- L10_significance [181] full_cag_graph vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.002098159193145377, -0.002151196295236746), ('ci_high', 0.0015300215232835201, 0.0015020852477556357)]
- L10_significance [182] gliner_baseline vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.540907147357998, -0.5408411565059571), ('ci_high', -0.4620645573665708, -0.46158958476839274)]
- L10_significance [184] gpu_bert_fair vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.06097571593821138, -0.06145108319695891), ('ci_high', -0.00526387935775996, -0.004454920378286875)]
- L10_significance [185] gpu_bert_fair_run_bert-base-cased_s42 vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.09274172782984413, -0.09248165215907156), ('ci_high', -0.03394196572011032, -0.03295866176914386)]
- L10_significance [186] gpu_bert_fair_run_bert-base-cased_s43 vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.0929432873402477, -0.09230236928811264), ('ci_high', -0.03065223522089644, -0.029104443108789124)]
- L10_significance [187] gpu_bert_fair_run_bert-base-cased_s44 vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.11359511216036466, -0.11471654400958975), ('ci_high', -0.05105072974909597, -0.05141797575386897)]
- L10_significance [188] gpu_bert_fair_run_jjzha__jobbert-base-cased_s42 vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.061536279825315954, -0.06158710201844708), ('ci_high', -0.00547521776753046, -0.004271638444746095)]
- L10_significance [189] gpu_bert_fair_run_jjzha__jobbert-base-cased_s43 vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.08257575757575752, -0.08213291316828908), ('ci_high', -0.021541107007549187, -0.021474400942778527)]
- L10_significance [190] gpu_bert_fair_run_jjzha__jobbert-base-cased_s44 vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.10810907815586057, -0.11000406996663548), ('ci_high', -0.04577068922807215, -0.046091380875387444)]
- L10_significance [192] mistral_gliner_taxonomy vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.0032227349300519847, -0.0032412143676396887), ('ci_high', -0.000563635539848617, -0.0005694209558300134)]
- L10_significance [193] qlora_loop_v1 vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.03271617176425623, -0.03209939047859234), ('ci_high', 0.02347583805279496, 0.023642611683848846)]
- L10_significance [194] qlora_loop_v2 vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.029530666687558993, -0.03042469772751466), ('ci_high', 0.018819122778295005, 0.02072519437191256)]
- L10_significance [195] qlora_loop_v3 vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.06254860344764546, -0.06292423361782684), ('ci_high', -0.006554934933833634, -0.007082850951405595)]
- L10_significance [196] qlora_loop_v4 vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.0035925489043610037, -0.004076631269289033), ('ci_high', 0.05174850402009368, 0.05202314368370298)]
- L10_significance [197] safe_wrapper vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.0017236460700270628, -0.0017657948866497408), ('ci_high', 0.0018194078882498577, 0.0018001479467546488)]
- L10_significance [198] safe_wrapper_boundary_refiner vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', 0.0002918751208287329, 0.0002945623418825205), ('ci_high', 0.0028965858310936454, 0.0029554039481448635)]
- L10_significance [199] safe_wrapper_full_cag_graph vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.0017571991639497853, -0.0018277761553257), ('ci_high', 0.0018172074258303583, 0.0018261519668923976)]
- L10_significance [200] safe_wrapper_mistral_gliner_taxonomy vs mistral_lora / delta_exact_span_counts:micro_f1[label=SOFT_SKILL][population=subset974]: [('ci_low', -0.0028530639496696653, -0.0028221864295913113), ('ci_high', -0.000297233380459172, -0.00029490565859113804)]
- L10_significance [201] bert_baseline vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.26086956521739135, -0.26097560975609757), ('ci_high', -0.16890080428954424, -0.16912751677852356)]
- L10_significance [202] full_cag_graph vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.0051679586563307955, -0.005174644243208237), ('ci_high', 0.010666666666666602, 0.010781671159029727)]
- L10_significance [203] gliner_baseline vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.7854406130268199, -0.7855361596009974), ('ci_high', -0.7076326002587322, -0.7079530638852672)]
- L10_significance [205] gpu_bert_fair vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.028833551769331667, -0.029055690072639195), ('ci_high', 0.03886010362694292, 0.038514442916093516)]
- L10_significance [206] gpu_bert_fair_run_bert-base-cased_s42 vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.04303797468354431, -0.042857142857142816), ('ci_high', 0.024691358024691357, 0.02506596306068598)]
- L10_significance [207] gpu_bert_fair_run_bert-base-cased_s43 vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.06290956749672338, -0.062421972534332126)]
- L10_significance [208] gpu_bert_fair_run_bert-base-cased_s44 vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.0670103092783505, -0.06692406692406683), ('ci_high', 0.004901960784313708, 0.00495662949194553)]
- L10_significance [209] gpu_bert_fair_run_jjzha__jobbert-base-cased_s42 vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.03026315789473688, -0.030544488711819362), ('ci_high', 0.036989795918367374, 0.037275064267352165)]
- L10_significance [210] gpu_bert_fair_run_jjzha__jobbert-base-cased_s43 vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.02617801047120416, -0.02583025830258301), ('ci_high', 0.04419191919191923, 0.044499381953028494)]
- L10_significance [211] gpu_bert_fair_run_jjzha__jobbert-base-cased_s44 vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.011642949547218673, -0.01146496815286624), ('ci_high', 0.05555555555555547, 0.0550688360450563)]
- L10_significance [213] mistral_gliner_taxonomy vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.00520833333333337, -0.005228758169934622), ('ci_high', 0.010610079575596898, 0.010935601458080146)]
- L10_significance [214] qlora_loop_v1 vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.10978835978835977, -0.10904255319148937), ('ci_high', -0.03629536921151444, -0.03425559947299073)]
- L10_significance [215] qlora_loop_v2 vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.09541984732824427, -0.09316770186335399), ('ci_high', -0.023839397741530655, -0.02288021534320328)]
- L10_significance [216] qlora_loop_v3 vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.11793611793611791, -0.11794871794871797), ('ci_high', -0.041184041184041176, -0.04230769230769238)]
- L10_significance [217] qlora_loop_v4 vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.051724137931034475, -0.05179282868525892), ('ci_high', 0.010178117048346036, 0.011363636363636354)]
- L10_significance [218] safe_wrapper vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.006211180124223614, -0.006127450980392135), ('ci_high', 0.007633587786259444, 0.007585335018963302)]
- L10_significance [219] safe_wrapper_boundary_refiner vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_high', 0.008750000000000036, 0.008939974457215838)]
- L10_significance [220] safe_wrapper_full_cag_graph vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.0060753341433779084, -0.006188118811881194), ('ci_high', 0.007547169811320753, 0.007672634271099765)]
- L10_significance [221] safe_wrapper_mistral_gliner_taxonomy vs mistral_lora / delta_bucket_counts:recall[bucket=S1][population=subset974]: [('ci_low', -0.008000000000000007, -0.008010680907877266)]
- L10_significance [222] bert_baseline vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.38596491228070173, -0.39090909090909093), ('ci_high', -0.1531531531531532, -0.15322580645161293)]
- L10_significance [224] gliner_baseline vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.761467889908257, -0.7631578947368421), ('ci_high', -0.5803571428571429, -0.5811965811965812)]
- L10_significance [226] gpu_bert_fair vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.14406779661016944, -0.14655172413793105), ('ci_high', 0.05504587155963303, 0.05555555555555558)]
- L10_significance [227] gpu_bert_fair_run_bert-base-cased_s42 vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.14876033057851246, -0.14035087719298245), ('ci_high', 0.060869565217391286, 0.05714285714285716)]
- L10_significance [228] gpu_bert_fair_run_bert-base-cased_s43 vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.2153846153846154, -0.2142857142857143), ('ci_high', 0.008547008547008517, 0.008474576271186418)]
- L10_significance [229] gpu_bert_fair_run_bert-base-cased_s44 vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.12962962962962965, -0.12844036697247707), ('ci_high', 0.08108108108108103, 0.0818181818181819)]
- L10_significance [230] gpu_bert_fair_run_jjzha__jobbert-base-cased_s42 vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.14678899082568808, -0.1416666666666666), ('ci_high', 0.05454545454545445, 0.06034482758620696)]
- L10_significance [231] gpu_bert_fair_run_jjzha__jobbert-base-cased_s43 vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.10185185185185186, -0.09999999999999998), ('ci_high', 0.08064516129032262, 0.08196721311475408)]
- L10_significance [232] gpu_bert_fair_run_jjzha__jobbert-base-cased_s44 vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.05882352941176472, -0.06194690265486724), ('ci_high', 0.11009174311926606, 0.11111111111111116)]
- L10_significance [235] qlora_loop_v1 vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.15740740740740733, -0.15702479338842978), ('ci_high', 0.016949152542372836, 0.017699115044247704)]
- L10_significance [236] qlora_loop_v2 vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.05660377358490565, -0.057851239669421406), ('ci_high', 0.08108108108108114, 0.07826086956521738)]
- L10_significance [237] qlora_loop_v3 vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.13793103448275856, -0.14035087719298245), ('ci_high', 0.01904761904761909, 0.01834862385321101)]
- L10_significance [238] qlora_loop_v4 vs mistral_lora / delta_bucket_counts:recall[bucket=S2][population=subset974]: [('ci_low', -0.16822429906542058, -0.16666666666666674), ('ci_high', 0.00925925925925919, 0.00917431192660556)]
- L10_significance [247] gpu_bert_fair vs mistral_lora / delta_bucket_counts:recall[bucket=S3][population=subset974]: [('ci_low', -0.5555555555555556, -0.5789473684210527)]
- L10_significance [249] gpu_bert_fair_run_bert-base-cased_s43 vs mistral_lora / delta_bucket_counts:recall[bucket=S3][population=subset974]: [('ci_low', -0.5625, -0.5714285714285714), ('ci_high', -0.052631578947368474, 0.0)]
- L10_significance [251] gpu_bert_fair_run_jjzha__jobbert-base-cased_s42 vs mistral_lora / delta_bucket_counts:recall[bucket=S3][population=subset974]: [('ci_high', 0.0, -0.05263157894736836)]
- L10_significance [253] gpu_bert_fair_run_jjzha__jobbert-base-cased_s44 vs mistral_lora / delta_bucket_counts:recall[bucket=S3][population=subset974]: [('ci_high', 0.125, 0.11764705882352933)]
- L10_significance [256] qlora_loop_v1 vs mistral_lora / delta_bucket_counts:recall[bucket=S3][population=subset974]: [('ci_low', -0.4375, -0.42105263157894735)]
- L10_significance [257] qlora_loop_v2 vs mistral_lora / delta_bucket_counts:recall[bucket=S3][population=subset974]: [('ci_high', 0.10526315789473684, 0.11111111111111116)]
- L10_significance [259] qlora_loop_v4 vs mistral_lora / delta_bucket_counts:recall[bucket=S3][population=subset974]: [('ci_low', -0.3529411764705882, -0.36842105263157887), ('ci_high', 0.10526315789473684, 0.11111111111111105)]
- L10_significance [264] bert_baseline vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.5316846986089644, -0.5307420494699646), ('ci_high', -0.462406015037594, -0.4639405204460967)]
- L10_significance [265] full_cag_graph vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_high', 0.002277904328018221, 0.0022883295194507935)]
- L10_significance [266] gliner_baseline vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.5719874804381846, -0.5713271823988645), ('ci_high', -0.5044843049327354, -0.5051775147928994)]
- L10_significance [268] gpu_bert_fair vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.06612784717119757, -0.06381322957198443), ('ci_high', -0.009216589861751112, -0.00913562895291642)]
- L10_significance [269] gpu_bert_fair_run_bert-base-cased_s42 vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.1079136690647482, -0.105668299510147), ('ci_high', -0.04720406681191003, -0.04504504504504514)]
- L10_significance [270] gpu_bert_fair_run_bert-base-cased_s43 vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.10894660894660901, -0.10859728506787325), ('ci_high', -0.04652936689549958, -0.04668989547038327)]
- L10_significance [271] gpu_bert_fair_run_bert-base-cased_s44 vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.11935953420669582, -0.118391660461653), ('ci_high', -0.059558823529411775, -0.058004640371229654)]
- L10_significance [272] gpu_bert_fair_run_jjzha__jobbert-base-cased_s42 vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.06553585196607559, -0.06465214335910052), ('ci_high', -0.008547008547008628, -0.009781790820165615)]
- L10_significance [273] gpu_bert_fair_run_jjzha__jobbert-base-cased_s43 vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.08018154311649006, -0.08046817849305055), ('ci_high', -0.019746121297602337, -0.018745493871665464)]
- L10_significance [274] gpu_bert_fair_run_jjzha__jobbert-base-cased_s44 vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.09459459459459463, -0.09453471196454943), ('ci_high', -0.03416370106761568, -0.0341074020319303)]
- L10_significance [276] mistral_gliner_taxonomy vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_high', 0.002307692307692344, 0.0023006134969325576)]
- L10_significance [277] qlora_loop_v1 vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.04189944134078216, -0.04374520337682275), ('ci_high', 0.014430014430014348, 0.015162454873646203)]
- L10_significance [278] qlora_loop_v2 vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.01938851603281133, -0.02078693392724562), ('ci_high', 0.036958066808813084, 0.03543022415039776)]
- L10_significance [279] qlora_loop_v3 vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.06167400881057261, -0.06062874251497008), ('ci_high', -0.0014925373134329067, -0.0021707670043414895)]
- L10_significance [280] qlora_loop_v4 vs mistral_lora / delta_bucket_counts:recall[bucket=S4][population=subset974]: [('ci_low', -0.01067887109077037, -0.009601181683899562), ('ci_high', 0.043170559094125927, 0.042615723732549626)]
- L10_significance [1005] Full-noPrereq (ablation) vs Full legacy (pre-tuning) / delta_ndcg10: [('value', -0.08176500966386613, -0.08178493116864194), ('ci_low', -0.09796467337074613, -0.09800315459023734), ('ci_high', -0.06456374705477454, -0.06459073562754906)]

## Provenance sha256 differences (35 unique paths)

- `.` in L10_significance
- `artifacts/skillgraphlm/evals_gpu/robustness_bert_fair/predictions.jsonl` in L01_extraction
- `artifacts/skillgraphlm/evals_gpu/test974_bert_fair/predictions.jsonl` in L01_extraction
- `artifacts/skillgraphlm/evals_gpu/xdata_bert_fair/predictions.jsonl` in L01_extraction
- `inputs/evals/research/L03_robustness/MANIFEST.json` in L03_robustness
- `inputs/evals/research/L11_human_eval/answer_keys/P4b_key.csv` in L11_human_eval
- `reports/skillgraphlm/course_recommendation_benchmark_v2.json` in L09_course_rec
- `reports/skillgraphlm/evals/L01_extraction/claims_reconciliation.csv` in L01_extraction
- `reports/skillgraphlm/evals/L01_extraction/per_unit_scores.jsonl` in L10_significance
- `reports/skillgraphlm/evals/L02_generalization/per_unit_scores.jsonl` in L10_significance
- `reports/skillgraphlm/evals/L08_graph_retrieval/per_unit_scores.jsonl` in L10_significance
- `reports/skillgraphlm/evals/L09_course_rec/per_unit_scores.jsonl` in L10_significance
- `reports/skillgraphlm/linking_error_analysis.md` in L06_linking
- `reports/skillgraphlm/money_table.md` in L06_linking
- `reports/skillgraphlm/qlora_loop_test_metrics.json` in L01_extraction
- `reports/skillgraphlm/qlora_loop_v2_test_metrics.json` in L01_extraction
- `reports/skillgraphlm/qlora_loop_v3_test_metrics.json` in L01_extraction
- `reports/skillgraphlm/qlora_loop_v4_test_metrics.json` in L01_extraction
- `scripts/build_offline_aliases.py` in L02_generalization, L06_linking
- `src/skillgraphlm/context/cached_context_builder.py` in L07_compaction
- `src/skillgraphlm/context/context_compactor.py` in L07_compaction
- `src/skillgraphlm/eval/build_relevance_labels.py` in L09_course_rec
- `src/skillgraphlm/evals/linking_evals.py` in L06_linking
- `src/skillgraphlm/extract/candidate_merger.py` in L05_wrapper
- `src/skillgraphlm/extract/dictionary_extractor.py` in L04_calibration, L05_wrapper
- `src/skillgraphlm/normalize/skill_alias_builder.py` in L02_generalization
- `src/skillgraphlm/normalize/taxonomy_linker.py` in L05_wrapper
- `src/skillgraphlm/pipeline/smoke_runner.py` in L06_linking
- `src/skillgraphlm/policy/source_aware_policy.py` in L05_wrapper
- `src/skillgraphlm/train/build_linker_dataset.py` in L06_linking
- `src/skillgraphlm/train/train_taxonomy_reranker.py` in L06_linking
- `src/skillgraphlm/verify/boundary_refiner.py` in L05_wrapper
- `src/skillgraphlm/verify/boundary_selector.py` in L05_wrapper
- `src/skillgraphlm/verify/confidence_calibrator.py` in L05_wrapper
- `src/skillgraphlm/verify/span_verifier.py` in L05_wrapper

## Verdict and causes of every difference

**Rename effect on numbers: none found after fixing one bug (D-R1-06).** The full-worktree comparison above is confounded by inputs that did not exist when the old results were committed; each confound was isolated and re-run:

1. **L01/L02/L10 extra records (183 + 99 + 24) and L10 CI shifts (134 records, value identical, CI differ by 1e-5..1e-3), L01 `nervaluate_oracle_agreement.n_units` 22 -> 25 and 212 L01 detail leaves.** Cause: GPU job dirs finished after the committed runs (L01/L02 06:54/06:58Z; `robustness_bert_fair` DONE 07:03, `xdata_bert_fair` 07:07, `test974_bert_fair` 07:31; `l15_*`, `l16_scores` 09:19-11:48) are now discovered (`discover_gpu_systems`, L10 `central`). Adding systems shifts the per-system bootstrap seed offsets (`seed + 97*j + mi`) and the Holm family sizes. Proof: re-running L01, L02 and L10 in an isolated copy (`/usr/data/models/skillllm-v2-stage2/r1_isolated`, same code, new dirs hidden, and the L13-L17 reports removed) gives **3173 records: 3172 identical, 1 different, 0 only-in-new, 0 only-in-old; L10 1056/1056 identical including every CI.** The single difference is `L01 claims_reconciliation_mismatch_count`: the mismatch count itself (158) is identical; `n_units` (claims scanned) 651 -> 634 because the isolated copy lacks MODEL_CARD.md (20 claims) and README.md was edited (+3).
2. **L09 `label_builder/imports_system_code` 0 -> 2:** real rename bug (substring `graph` in package name `skillgraphlm`), fixed in `course_rec.py` (D-R1-06). After the fix the record is 0 again.
3. **L09 `Full-noPrereq (ablation)` rows (3-6 records, e.g. violation rate 0.4811 vs 0.4819, ndcg@10[SG-v1] 0.67850 vs 0.67848):** pre-existing nondeterminism, NOT the rename. Same code, only `PYTHONHASHSEED` varied: seeds 0 and 1 reproduce the committed numbers exactly (385/385 identical both times); three runs with random hash seeds gave 382/385, 382/385, 379/385 identical. The no-prerequisite ranking path has a string-set-order tie-break. Recommended fix (not applied: `run_research_evals.sh` was being executed by other agents): export `PYTHONHASHSEED=0` in `launch()`, or sort the tie-break.
4. **Provenance sha256 differences (35 unique paths; L05 5320, L07 1120 entries):** all are source/report files whose text was rewritten by the rename (`src/**/*.py`, `REPORT.md`, `results.json` of upstream layers) or files that changed during this program; data files (`data/**`, `inputs/courses/**`, gold) are byte-identical.
5. **Old eval suite (`scripts/run_eval_suite.sh --no-gate`):** 10/10 modules, 711 results; 703 identical, 8 differ = `e2e.*latency` wall-clock means; integrity controls 37/37 pass, cross-checks 5 ok / 6 skipped, 0 regressions, exit 0 (same as the committed run).
6. Historical-evidence files (`naming_audit/*`, `research_refresh/{codebase_audit,refresh_actions,run_manifest}`) are restored verbatim from main (D-R1-01) and are not part of any results.json comparison.
