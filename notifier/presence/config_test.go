package presence

import "testing"

func TestProductionConfigsRemainValid(t *testing.T) {
	if err := BikeConfig().Validate(); err != nil {
		t.Fatalf("BikeConfig: %v", err)
	}
	if err := PersonConfig().Validate(); err != nil {
		t.Fatalf("PersonConfig: %v", err)
	}
}
