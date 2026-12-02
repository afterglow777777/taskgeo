# Fig. 4 task constraints

Run the following from this directory.

    python -B replay_fig4.py --fixtures "$ARTIFACTS/evaluation/simulation/task_constraints"

The replay reads Figure 4 candidate records from an external [artifact snapshot](../../ARTIFACTS.md). It applies each selection rule to the archived predictions, then checks the selected candidate against the recorded choices. It requires only Python 3.

| Case | Earlier choice | Task-conditioned choice |
| --- | --- | --- |
| Hammer head clearance | Candidate 14 | Candidate 45, original rank 2 |
| Tube insertion | Candidate 19 | Candidate 8, original rank 8 |
| Lever, continuous figure objective | Proposal 110, capacity unavailable | Proposal 90, original rank 4, predicted capacity 6.57 N m |
| Lever, historical 1–4 N m protocol | Native candidates with bilateral contacts and optimal LP status | First native candidate above 1.2 times each requested load, giving 201 / 201 / 201 / 90 |

The hammer and insertion replay uses recorded feasibility flags. The lever replay ranks the saved torque capacity of each bilateral, optimally solved candidate. The workflow covers neither recomputation of contact patches from model inputs nor new physical execution. The latest Fig. 4 uses continuous ordering of scores already available from the historical run. The historical lever selection used the thresholded rule and the latest figure uses the recorded pre-load poses. Predicted capacity is an LP quantity under the fixed per-jaw normal constraint.

## Source and verification

[SOURCE_SHA256SUMS](SOURCE_SHA256SUMS) gives input identities and SHA-256 hashes. The released Python sources are byte-identical copies from the executing project directories. The fixture titled recorded_candidates contains only selected evidence fields, with the expected hashes recorded for the eight referenced source files. All eight paths resolved to byte-identical local files when checked.

With Python 3.9.13, NumPy 1.21.5 and SciPy 1.9.1 the following were also verified locally.

    python -B -s -m unittest discover -s clearance_insertion -p test_t18_query.py -v
    python -B -s lever/test_pivot_cpu.py

The first command runs 11 CPU tests of task geometry, model-independent query and ranking contracts. The second runs four CPU tests of the pivot LP and its caller on synthetic contacts, including the fixed jaw-normal budget, gravity moment sign and absent-jaw behavior. The test helper test_rerank_native_cpu.py supplies the synthetic planner used by test_pivot_cpu.py. Its separate full source-lock integration test requires the original repository layout.

## Original execution entry points and inputs

| Runtime | Source identity | Inputs required to rerun from the original experiment |
| --- | --- | --- |
| Hammer head clearance | Original entry scripts/asset_head_query.py under semantic_extension_revision2_20261015. Its saved query receipt identifies t18_query.py and the cached arrays, context, constants and constraint lock. | Original frozen hammer cache JSON and NPZ, context.json, t18_main/constants.json, head_clear/parameter_lock.json, and a PyBullet geometry adapter. Querying the cached geometry uses sim_support, frozen Panda hand/gripper geometry and the frozen contact modules. Earlier candidate cache hashes in the query receipt and the later figure cache copy have separate identities. |
| Tube insertion | Original entry t18_predict.py, using t18_tasks.build_tasks and t18_query.query_all. The saved insertion plan locks both staged modules and checkpoint ae243f0a4526a151fb3eae0d5a43e9a519a25db9713144f8dc80a65d3f2e643d. | Need the locked case definition, original cache JSON and NPZ with candidate record receipt, observation NPZ, the original context builder and t18 constants, and Panda collision geometry. To rebuild candidate predictions, also supply the checkpoint, source-locked inference stack and scene assets. |
| Lever pivot | runtime/rerank_native.py and its isolated runtime snapshot are from taskgeo_lever_showcase_v3. The historical source manifest confirms rerank_native.py; the staged snapshot copies match its embedded hashes. | Native Panda planner output with full per-proposal predictions, frozen r60c checkpoint, the locked compact_patch_planner, panda_contact, prob_patch and rich_contact modules, panda_contact_origin with the hashed Panda finger mesh, the public hand/IK gate rows, and the scene pose and material receipts. Recreating these inputs involves the original Isaac scene and Panda runtime. |

The minimal package leaves full prediction arrays, mesh assets, physical execution launchers and video records in their source archives pending the release asset review. The included theta JSONs describe the historical world-frame requests for the hammer and insertion cases. They are setup evidence for the query, while the replay consumes recorded outcomes. The repository data inventory also links the [Fig. 4 quantitative CSVs](../../ARTIFACTS.md).
