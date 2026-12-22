import pytest
from asterion_bci.eeg import EEGFrame, summarize

def test_observation_and_summary_are_provenanced():
    f=EEGFrame("host-a","eeg-1",123,250,("Fz","Cz"),((1.,-1.,1.,-1.),(2.,2.,2.,2.)),source="synthetic")
    assert f.observation()["schema"] == "asterion.eeg.observation.v1"
    out=summarize(f)
    assert out["features"][0]["rms_uv"] == 1
    assert out["features"][1]["rms_uv"] == 0
    assert out["interpretation"]["status"] == "not_performed"

def test_rejects_malformed_or_ambiguous_units():
    with pytest.raises(ValueError): EEGFrame("h","s",0,0,("Cz",),((1.,2.),)).validate()
    with pytest.raises(ValueError): EEGFrame("h","s",0,250,("Cz",),((1.,2.),),units="V").validate()
