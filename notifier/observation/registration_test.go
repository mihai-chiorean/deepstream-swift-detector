package observation

import (
	"math"
	"testing"
)

func TestRegistrationTransformMapsIdentity(t *testing.T) {
	box := BBox{X: 10, Y: 20, W: 30, H: 40}
	got, ok := (RegistrationTransform{Scale: 1}).RegisterBBox(box)
	if !ok || got != box {
		t.Fatalf("identity got=%+v ok=%t", got, ok)
	}
}

func TestRegistrationTransformMatchesInverseTranslationAndScale(t *testing.T) {
	got, ok := (RegistrationTransform{TranslationX: 2, TranslationY: -1, Scale: 2}).RegisterBBox(
		BBox{X: 22, Y: 39, W: 20, H: 10},
	)
	if !ok || math.Abs(got.X-10) > 1e-9 || math.Abs(got.Y-20) > 1e-9 ||
		math.Abs(got.W-10) > 1e-9 || math.Abs(got.H-5) > 1e-9 {
		t.Fatalf("got=%+v ok=%t", got, ok)
	}
}

func TestRegistrationTransformRejectsInvalidScale(t *testing.T) {
	if _, ok := (RegistrationTransform{}).RegisterBBox(BBox{X: 1, Y: 1, W: 1, H: 1}); ok {
		t.Fatal("zero scale accepted")
	}
}
