def forward(self, x):
    fc1 = self.fc1(x);  x = None
    act = self.act(fc1);  fc1 = None
    fc2 = self.fc2(act);  act = None
    return fc2
