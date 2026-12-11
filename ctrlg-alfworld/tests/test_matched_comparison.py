"""Check matched inputs/settings, cache controls and paired scoring."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from ctrlg_alfworld import matched_comparison as matched
from ctrlg_alfworld.generation import GeneratedChunk
from ctrlg_alfworld.prompts import EpisodeHistory, PROMPT_FORMAT
from ctrlg_alfworld.skills import SkillSet
from test_backend_integration import CharacterTokenizer, STATE

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("compare_backends_test", ROOT/"scripts/compare_backends.py")
cli = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cli)


class Tokenizer(CharacterTokenizer):
    eos_token_id, bos_token_id, pad_token_id = 0, None, 0
    chat_template = "test canonical template"

    def encode(self, text, add_special_tokens=False):
        pieces = text.split("><")
        ids = list(map(ord, pieces[0]))
        for piece in pieces[1:]:
            ids.extend([128, *map(ord, piece)])
        return ids

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        return "".join("><" if i == 128 else chr(i) for i in ids)

    def get_vocab(self):
        return {**{chr(i):i for i in range(128)}, "><":128}

    def apply_chat_template(self, messages, *, add_generation_prompt, enable_thinking, **kwargs):
        return "\n".join(m["content"] for m in messages) + ("\n<think>" if add_generation_prompt and enable_thinking else "")


@pytest.fixture
def skills():
    return SkillSet.from_file(ROOT/"templates/SKILLS.md")


def sample(tokenizer, skills, *, step=0, selected=True, thinking=True, prompt="P"):
    return dict(episode=0, step=step, sample=0, model="model-a", enable_thinking=thinking,
        prompt_format=PROMPT_FORMAT, skills_sha256=skills.content_sha256,
        selected_for_execution=selected,
        gamefile="/data/pick_and_place_simple/trial/game.tw-pddl", task_key="put",
        prompt_text=prompt, prompt_token_ids=tokenizer.encode(prompt),
        thought_token_ids=tokenizer.encode("reason</think>" if thinking else ""),
        thought_stop_found=True, thought_truncated=False,
        state_token_ids=tokenizer.encode(STATE+"</state><"),
        state_stop_found=True, state_truncated=False,
        admissible_gt=["look", "ORACLE_ONLY_DO_NOT_PROMPT"], action="look")


@pytest.fixture
def fixture(skills):
    tokenizer = Tokenizer()
    return matched.make_fixture([sample(tokenizer,skills)], tokenizer, skills)


@pytest.mark.parametrize("thinking", [True,False])
def test_fixture_freezes_phases_repairs_boundary_and_excludes_retry_weighting(skills,thinking):
    tokenizer = Tokenizer()
    rows = [sample(tokenizer,skills,thinking=thinking),
            sample(tokenizer,skills,step=1,selected=False,thinking=thinking)]
    fixture = matched.make_fixture(rows,tokenizer,skills)
    assert len(fixture["cases"]) == 1
    case = fixture["cases"][0]
    suffixes = case["phase_suffix_token_ids"]
    assert set(suffixes) == ({"thought","state","action"} if thinking else {"state","action"})
    head = tokenizer.decode(suffixes["action"])
    assert head.endswith("<state>"+STATE+"</state><action>")
    assert "</state><<action>" not in head
    assert "ORACLE_ONLY" not in tokenizer.decode(case["prompt_token_ids"]+suffixes["action"])
    assert fixture["profiles"]["greedy"] == dict(thought=0,state=0,action=0)
    assert fixture["profiles"]["collection"] == dict(thought=0,state=.7,action=.7)
    assert fixture["sampling"] == dict(top_k=-1, top_p=1, min_p=0, repetition_penalty=1)


@pytest.mark.parametrize("change,match", [
    ({"prompt_format":"old"},"prompt_format"),
    ({"skills_sha256":"other"},"skills"),
    ({"prompt_token_ids":[88]},"prompt tokens"),
])
def test_fixture_rejects_incompatible_source(skills,change,match):
    tokenizer=Tokenizer()
    with pytest.raises(ValueError,match=match):
        matched.make_fixture([{**sample(tokenizer,skills),**change}],tokenizer,skills)


class Engine:
    cache_probe=None
    def __init__(self,tokenizer,*,thought="reason"):
        self.tokenizer,self.thought,self.calls=tokenizer,thought,[]
    def generate(self,ids,phase,temperature,seed):
        self.calls.append((list(ids),phase,temperature,seed))
        text={"thought":self.thought+"</think>","state":STATE+"</state><","action":"look</action>"}[phase]
        return GeneratedChunk(text,tuple(self.tokenizer.encode(text)),True,False,.01,telemetry={})


def test_replay_uses_identical_requests_despite_different_arm_outputs(fixture,skills):
    tokenizer=Tokenizer()
    first,second=Engine(tokenizer,thought="first"),Engine(tokenizer,thought="second")
    quiet=lambda *args,**kwargs:None
    a=matched.replay(first,tokenizer,fixture,skills,progress=quiet)
    b=matched.replay(second,tokenizer,fixture,skills,progress=quiet)
    assert first.calls == second.calls
    assert len(a) == len(b) == 6
    assert all("ORACLE_ONLY" not in tokenizer.decode(ids) for ids,*_ in first.calls)
    assert all(r["state_schema_valid"] for r in a if r["phase"]=="state")
    assert all(r["action_was_admissible"] for r in a if r["phase"]=="action")
    assert [r["prompt_sha256"] for r in a] == [r["prompt_sha256"] for r in b]


def test_hf_sampling_config_disables_top_k_and_sets_shared_parameters():
    config=matched.hf_generation_config(dict(top_k=-1,top_p=.9,min_p=0,repetition_penalty=1),
        [0,7],temperature=.7,budget=32,pad_token_id=0)
    assert config.do_sample and config.temperature == .7
    assert config.top_k == 0 and config.top_p == .9 and config.min_p == 0
    assert config.repetition_penalty == 1 and config.eos_token_id == [0,7]
    assert config.max_new_tokens == 32 and config.min_new_tokens == 0 and config.num_beams == 1


def test_hf_passes_exact_ids_and_explicit_config(fixture):
    tokenizer=Tokenizer()
    captured={}
    def generate(**kwargs):
        captured.update(kwargs)
        return torch.cat([kwargs["input_ids"],torch.tensor([tokenizer.encode("look</action>")])],dim=1)
    engine=object.__new__(matched.HFEngine)
    engine.model=SimpleNamespace(generate=generate)
    engine.tokenizer,engine.fixture,engine.device=tokenizer,fixture,"cpu"
    engine.eos_token_ids=[0]
    result=engine.generate([80,81],"action",.7,123)
    assert captured["input_ids"].tolist()==[[80,81]]
    assert captured["attention_mask"].tolist()==[[1,1]]
    assert captured["generation_config"].top_k==0
    assert "use_model_defaults" not in captured
    assert result.text=="look</action>" and result.stop_found


def test_hf_neutralizes_loaded_model_generation_defaults(fixture,monkeypatch):
    import transformers
    from unittest.mock import Mock
    model=SimpleNamespace(generation_config=transformers.GenerationConfig(top_p=.1,top_k=5,bad_words_ids=[[9]]))
    model.to=lambda device:model
    model.eval=lambda:model
    load=Mock(return_value=model)
    monkeypatch.setattr(transformers.AutoConfig,"from_pretrained",lambda *a,**kw:SimpleNamespace(model_type="test"))
    monkeypatch.setattr(transformers.AutoModelForCausalLM,"from_pretrained",load)
    monkeypatch.setattr(matched,"eos_ids",lambda *args:[0])
    engine=matched.HFEngine("local",Tokenizer(),fixture,device="cpu")
    assert engine.model.generation_config.top_p != .1
    assert engine.model.generation_config.top_k != 5
    assert engine.model.generation_config.bad_words_ids is None
    assert load.call_args.kwargs["local_files_only"] is True
    assert load.call_args.kwargs["dtype"] is torch.bfloat16


def server_manifest(tmp_path,cache="on"):
    return dict(model=str(tmp_path.resolve()),prompt_format=PROMPT_FORMAT,vllm_version="0.17.1",
        enable_prefix_caching=cache=="on",mamba_cache_mode="align" if cache=="on" else "none",
        dtype="bfloat16",tensor_parallel_size=1,max_num_seqs=1,max_model_len=16384,
        async_scheduling=False,speculative_decoding=False)


@pytest.mark.parametrize("key,value",[("enable_prefix_caching",False),("dtype","float16"),
    ("max_num_seqs",8),("mamba_cache_mode","none"),("model","other")])
def test_server_control_rejects_different_runtime(tmp_path,key,value):
    manifest={**server_manifest(tmp_path),key:value}
    with pytest.raises(ValueError,match=key):
        matched.validate_server_manifest(manifest,snapshot=tmp_path,cache="on",dtype="bfloat16",max_model_len=16384)


@pytest.mark.parametrize("cache",["on","off"])
def test_vllm_passes_matched_settings_and_verifies_cache(tmp_path,fixture,monkeypatch,cache):
    import openai
    tokenizer=Tokenizer()
    requests=[]
    def create(**kwargs):
        requests.append(kwargs)
        text="look</action>" if kwargs["stop"] else "x"
        return SimpleNamespace(choices=[SimpleNamespace(text=text,token_ids=tokenizer.encode(text),model_extra=None)],
            usage=SimpleNamespace(prompt_tokens=len(kwargs["prompt"]),completion_tokens=len(tokenizer.encode(text)),
                prompt_tokens_details=SimpleNamespace(cached_tokens=1 if cache=="on" else 0)))
    client=SimpleNamespace(get=lambda *args,**kwargs:{"version":"0.17.1"},completions=SimpleNamespace(create=create))
    monkeypatch.setattr(openai,"OpenAI",lambda **kwargs:client)
    monkeypatch.setattr(matched,"eos_ids",lambda *args:[0])
    manifest=tmp_path/"server.json"
    manifest.write_text(json.dumps(server_manifest(tmp_path,cache)))
    engine=matched.VLLMEngine(tmp_path,tokenizer,fixture,manifest=manifest,cache=cache,base_url="http://test/v1")
    result=engine.generate([80,81],"action",.7,123)
    request=requests[-1]
    assert request["prompt"]==[80,81] and request["temperature"]==.7 and request["max_tokens"]==32
    assert request["extra_body"]["top_k"]==-1 and request["extra_body"]["top_p"]==1
    assert request["extra_body"]["seed"]==123 and request["extra_body"]["stop_token_ids"]==[0]
    assert request["extra_body"]["add_special_tokens"] is False
    assert engine.cache_probe["cached_input_tokens"]==(1 if cache=="on" else 0)
    assert result.text=="look</action>"


def runs():
    contract=dict(profiles={"greedy":{}},sampling={"top_k":-1},
        replay_requests_expected=1,episodes_expected=1)
    record=dict(profile="greedy",seed=42,case="0:0",phase="action",prompt_sha256="same",
        request_seed=7,temperature=0,logical_input_tokens=5,generated_token_ids=[1,2],text="look</action>",
        action_was_admissible=True)
    episode=dict(profile="greedy",seed=42,game="game",success=True,initial_prompt_sha256="same")
    return {a:dict(arm=a,complete=True,contract=deepcopy(contract),replay=[deepcopy(record)],
        episodes=[deepcopy(episode)],cache_probe=None if a=="hf" else dict(cached_input_tokens=8 if a=="vllm_on" else 0))
        for a in matched.ARMS}


def test_comparison_separates_cache_divergence_and_paired_task_outcomes():
    data=runs()
    data["vllm_on"]["replay"][0].update(generated_token_ids=[1,3],text="inventory</action>")
    data["vllm_on"]["episodes"][0]["success"]=False
    report=matched.compare_runs(data)
    assert report["comparisons"]["hf_vs_vllm_off"]["first_divergences"]==[]
    cache=report["comparisons"]["vllm_off_vs_vllm_on"]
    assert cache["first_divergences"][0]["shared_prefix_tokens"]==1
    assert cache["paired_task_outcomes"]["greedy"]=={"1,0":1}


@pytest.mark.parametrize("kind",["contract","prompt","missing","incomplete","cache","initial_prompt"])
def test_comparison_refuses_unmatched_or_incomplete_results(kind):
    data=runs()
    run=data["vllm_off"]
    if kind=="contract":run["contract"]["sampling"]["top_k"]=50
    elif kind=="prompt":run["replay"][0]["prompt_sha256"]="different"
    elif kind=="missing":run["replay"]=[]
    elif kind=="incomplete":run["complete"]=False
    elif kind=="cache":run["cache_probe"]["cached_input_tokens"]=8
    else:run["episodes"][0]["initial_prompt_sha256"]="different"
    with pytest.raises(ValueError):matched.compare_runs(data)


def test_closed_loop_uses_fixed_games_initial_prompts_and_profile_settings(skills,monkeypatch):
    tokenizer=Tokenizer()
    game="/data/pick_and_place_simple/trial/game.tw-pddl"
    prompt=EpisodeHistory(tokenizer,skills.raw_markdown,"look around","room").prompt()
    fixture=matched.make_fixture([sample(tokenizer,skills,prompt=prompt)],tokenizer,skills,max_model_len=200000)
    initialized=[]
    discoveries=[]
    class Environment:
        def seed(self,seed):self.seed_value=seed
        def reset(self):
            return ["welcome\n\nroom\n\nYour task is to: look around"],{
                "extra.gamefile":[game],"admissible_commands":[["look"]]}
        def step(self,actions):
            assert actions==["look"]
            return ["complete"],[1],[True],{"won":[True]}
        def close(self):self.closed=True
    class Factory:
        game_files=["/other/pick_and_place_other/trial/game.tw-pddl",game]
        def __init__(self,*args,**kwargs):discoveries.append(1)
        def init_env(self,batch_size):
            assert self.game_files==[game] and self.num_games==1
            env=Environment();initialized.append(env);return env
    modules={name:ModuleType(name) for name in ("alfworld","alfworld.agents","alfworld.agents.environment")}
    modules["alfworld"].agents=modules["alfworld.agents"]
    modules["alfworld.agents"].environment=modules["alfworld.agents.environment"]
    modules["alfworld.agents.environment"].get_environment=lambda kind:Factory
    for name,module in modules.items():monkeypatch.setitem(sys.modules,name,module)
    engine=Engine(tokenizer)
    records=cli.run_games(engine,tokenizer,fixture,skills,ROOT/"configs/config_tw.yaml","train",2)
    assert len(records)==2 and all(r["success"] for r in records)
    assert len(discoveries)==1
    assert all(e.closed and e.seed_value==42 for e in initialized)
    assert [c[2] for c in engine.calls]==[0,0,0,0,.7,.7]


def test_prepare_cli_writes_fixture_and_rejects_overwrite(tmp_path,skills,monkeypatch):
    import transformers
    tokenizer=Tokenizer()
    monkeypatch.setattr(transformers.AutoTokenizer,"from_pretrained",lambda *args,**kwargs:tokenizer)
    samples=tmp_path/"samples.jsonl"
    samples.write_text(json.dumps(sample(tokenizer,skills))+"\n")
    output=tmp_path/"fixture.json"
    args=["prepare","--samples",str(samples),"--tokenizer","local","--out",str(output)]
    cli.main(args)
    fixture=json.loads(output.read_text())
    assert len(fixture["cases"])==1 and fixture["source_samples_sha256"]
    with pytest.raises(SystemExit):cli.main(args)
