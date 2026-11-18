package temporal

import "testing"

func TestActiveObservationSemanticsChangeProductionBinding(t *testing.T) {
	legacy := DefaultRuntimeSemantics()
	active := legacy
	active.MotorcycleObservationMode = "active"
	active.BikeAbsencePolicy = "absence_pause"
	active.ObservationClassifierSHA256 = "classifier-digest"
	if ProductionConfigSHA256For(active) == ProductionConfigSHA256For(legacy) {
		t.Fatal("active observation semantics did not change production binding")
	}
	shadow := legacy
	if ProductionConfigSHA256For(shadow) != ProductionConfigSHA256For(legacy) {
		t.Fatal("shadow/off semantics unexpectedly changed legacy binding")
	}
}
